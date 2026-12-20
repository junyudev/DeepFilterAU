// DeepFilterNet3 (standard or low-latency) on Apple BNNSGraph.
//
// The network is a one-hop Core ML graph exported by tools/convert_coreml.py: inputs are a
// 10-frame feature history plus every recurrent state `<name>_in`, outputs the ERB mask,
// deep-filter coefficients, local SNR and `<name>_out`. States are discovered from the
// graph and ping-pong between two buffers. Everything around the network is a C++ port of
// libDF's runtime (STFT, ERB/complex feature normalization, LSNR-based stage selection,
// deep filtering, attenuation limit, overlap-add) so behaviour matches the official engine.
// All memory is allocated in init(); process() performs no allocation, locking or syscalls
// (verified with RealtimeSanitizer, see tools/rtsan.sh).
#include "Engine.h"

#include <Accelerate/Accelerate.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string_view>
#include <vector>

namespace dfau {
namespace {

constexpr int kSr = 48000;
constexpr int kFft = 960;
constexpr int kHop = 480;
constexpr int kFreqs = kFft / 2 + 1;
constexpr int kErb = 32;
constexpr int kDf = 96;
constexpr int kOrder = 5;
constexpr int kHist = 10; // feature history consumed by the Core ML graph
constexpr int kMinErbFreqs = 2;
constexpr float kAlpha = 0.99f;     // calc_norm_alpha(48000, 480, tau = 1)
constexpr float kMinDbThresh = -15; // same thresholds as the official CLI
constexpr float kMaxDbThresh = 35;

using f16 = _Float16;

float freq2erb(float hz) { return 9.265f * std::log1p(hz / (24.7f * 9.265f)); }
float erb2freq(float erb) { return 24.7f * 9.265f * (std::exp(erb / 9.265f) - 1.0f); }

// Port of libDF::erb_fb: number of FFT bins per ERB band.
std::array<int, kErb> erbWidths()
{
	std::array<int, kErb> erb{};
	const float freqWidth = float(kSr) / kFft;
	const float lo = freq2erb(0), hi = freq2erb(kSr / 2.0f);
	const float step = (hi - lo) / kErb;
	int prev = 0, over = 0;
	for (int i = 1; i <= kErb; ++i) {
		const int fb = int(std::round(erb2freq(lo + i * step) / freqWidth));
		int n = fb - prev - over;
		if (n < kMinErbFreqs) {
			over = kMinErbFreqs - n;
			n = kMinErbFreqs;
		} else {
			over = 0;
		}
		erb[i - 1] = n;
		prev = fb;
	}
	erb[kErb - 1] += 1;
	int sum = 0;
	for (int n : erb) sum += n;
	erb[kErb - 1] -= sum - kFreqs;
	return erb;
}

struct Spectrum {
	std::array<float, kFreqs> re{}, im{};
};

class BnnsEngine final : public Engine {
public:
	// lookahead: conv/DF lookahead in frames the model was trained with (2 standard, 0 low-latency).
	bool init(const std::string& modelDir, int lookahead, float attenDb)
	{
		mLookahead = lookahead;
		mErb = erbWidths();
		for (int i = 0; i < kFft; ++i) {
			const double s = std::sin(0.5 * M_PI * (i + 0.5) / (kFft / 2));
			mWindow[i] = float(std::sin(0.5 * M_PI * s * s));
		}
		mFwd = vDSP_DFT_zop_CreateSetup(nullptr, kFft, vDSP_DFT_FORWARD);
		mInv = vDSP_DFT_zop_CreateSetup(nullptr, kFft, vDSP_DFT_INVERSE);
		if (!mFwd || !mInv) return false;

		bnns_graph_compile_options_t opt = BNNSGraphCompileOptionsMakeDefault();
		BNNSGraphCompileOptionsSetTargetSingleThread(opt, true);
		BNNSGraphCompileOptionsSetOptimizationPreference(opt, BNNSGraphOptimizationPreferencePerformance);
		mGraph = BNNSGraphCompileFromFile(modelDir.c_str(), nullptr, opt);
		BNNSGraphCompileOptionsDestroy(opt);
		if (mGraph.data == nullptr) return false;
		mCtx = BNNSGraphContextMake(mGraph);
		if (mCtx.data == nullptr) return false;
		BNNSGraphContextSetArgumentType(mCtx, BNNSGraphArgumentTypePointer);

		if (!bindArguments()) return false;

		const size_t page = size_t(getpagesize());
		mWorkspaceSize = BNNSGraphContextGetWorkspaceSize(mCtx, nullptr);
		mWorkspaceSize = (mWorkspaceSize + page - 1) / page * page;
		if (posix_memalign(&mWorkspace, page, std::max(mWorkspaceSize, page)) != 0) return false;
		std::memset(mWorkspace, 0, std::max(mWorkspaceSize, page)); // pre-fault pages

		setAttenLimit(attenDb);
		reset();
		// Warm up so first-use costs (page faults, lazy init) never hit the audio thread.
		for (int i = 0; i < 8; ++i) runModel();
		reset();
		return true;
	}

	~BnnsEngine() override
	{
		if (mCtx.data) BNNSGraphContextDestroy(mCtx);
		std::free(mGraph.data);
		std::free(mWorkspace);
		if (mFwd) vDSP_DFT_DestroySetup(mFwd);
		if (mInv) vDSP_DFT_DestroySetup(mInv);
	}

	int hop() const override { return kHop; }
	int delay() const override { return kFft - kHop + mLookahead * kHop; }

	void setAttenLimit(float db) override
	{
		const float lim = std::fabs(db);
		if (lim >= 100.0f) mLim = -1.0f; // unlimited
		else if (lim < 0.01f) mLim = 1.0f; // passthrough
		else mLim = std::pow(10.0f, -lim / 20.0f);
	}

	void reset() override
	{
		mAnalysisMem.fill(0);
		mSynthesisMem.fill(0);
		for (int i = 0; i < kErb; ++i) mMeanNorm[i] = -60.0f + i * (-30.0f / (kErb - 1));
		for (int i = 0; i < kDf; ++i) mUnitNorm[i] = 0.001f + i * (-0.0009f / (kDf - 1));
		for (auto& s : mRing) {
			s.re.fill(0);
			s.im.fill(0);
		}
		mRingHead = 0;
		mErbIn.fill(0);
		mSpecIn.fill(0);
		for (auto& st : mStates)
			for (auto& buf : st.buf) std::fill(buf.begin(), buf.end(), f16(0));
		mStateIdx = 0;
		mFrames = 0;
		mSkip = 0;
	}

	float process(const float* in, float* out) override
	{
		// Digital silence: same short-circuit as libDF.
		float e = 0;
		for (int i = 0; i < kHop; ++i) e += in[i] * in[i];
		mSkip = (e / kHop < 1e-7f) ? mSkip + 1 : 0;
		if (mSkip > 5) {
			std::fill_n(out, kHop, 0.0f);
			return kMinDbThresh;
		}

		Spectrum& cur = mRing[mRingHead];
		analysis(in, cur);
		mRingHead = (mRingHead + 1) % kOrder;
		pushFeatures(cur);
		++mFrames;

		// frame(i): i = 0 oldest .. kOrder-1 newest; the target lags mLookahead frames.
		const Spectrum& target = frame(kOrder - 1 - mLookahead);
		Spectrum& enh = mEnh;
		enh = target;
		float lsnr = kMinDbThresh;

		if (mFrames > mLookahead) {
			if (!runModel()) return NAN;
			lsnr = float(mLsnr);
			if (!std::isfinite(lsnr)) return NAN;
			if (lsnr < kMinDbThresh) { // only noise: zero mask
				enh.re.fill(0);
				enh.im.fill(0);
			} else if (lsnr <= kMaxDbThresh) { // regular: ERB mask + deep filter
				applyMask(enh);
				deepFilter(enh);
			} // else clean speech: leave untouched
		} else {
			enh.re.fill(0);
			enh.im.fill(0);
		}

		if (mLim >= 0.0f) { // attenuation limit: mix back some of the noisy target
			const float w = 1.0f - mLim;
			for (int k = 0; k < kFreqs; ++k) {
				enh.re[k] = enh.re[k] * w + target.re[k] * mLim;
				enh.im[k] = enh.im[k] * w + target.im[k] * mLim;
			}
		}
		synthesis(enh, out);
		return lsnr;
	}

private:
	size_t pos(const char* name) const { return BNNSGraphGetArgumentPosition(mGraph, nullptr, name); }
	const Spectrum& frame(int i) const { return mRing[(mRingHead + i) % kOrder]; }

	void analysis(const float* in, Spectrum& s) noexcept
	{
		for (int i = 0; i < kHop; ++i) {
			mBufRe[i] = mAnalysisMem[i] * mWindow[i];
			mBufRe[kHop + i] = in[i] * mWindow[kHop + i];
			mAnalysisMem[i] = in[i];
		}
		std::fill(mBufIm.begin(), mBufIm.end(), 0.0f);
		vDSP_DFT_Execute(mFwd, mBufRe.data(), mBufIm.data(), mSpecRe.data(), mSpecIm.data());
		constexpr float wnorm = float(2 * kHop) / float(kFft * kFft);
		for (int k = 0; k < kFreqs; ++k) {
			s.re[k] = mSpecRe[k] * wnorm;
			s.im[k] = mSpecIm[k] * wnorm;
		}
	}

	void synthesis(const Spectrum& s, float* out) noexcept
	{
		for (int k = 0; k < kFreqs; ++k) {
			mSpecRe[k] = s.re[k];
			mSpecIm[k] = s.im[k];
		}
		for (int k = kFreqs; k < kFft; ++k) { // Hermitian extension
			mSpecRe[k] = s.re[kFft - k];
			mSpecIm[k] = -s.im[kFft - k];
		}
		vDSP_DFT_Execute(mInv, mSpecRe.data(), mSpecIm.data(), mBufRe.data(), mBufIm.data());
		for (int i = 0; i < kHop; ++i) {
			out[i] = mBufRe[i] * mWindow[i] + mSynthesisMem[i];
			mSynthesisMem[i] = mBufRe[kHop + i] * mWindow[kHop + i];
		}
	}

	void pushFeatures(const Spectrum& s) noexcept
	{
		// ERB band energies in dB with exponential mean normalization.
		int bin = 0;
		std::array<float, kErb> erb{};
		for (int b = 0; b < kErb; ++b) {
			float p = 0;
			for (int j = 0; j < mErb[b]; ++j, ++bin) p += s.re[bin] * s.re[bin] + s.im[bin] * s.im[bin];
			const float x = 10.0f * std::log10(p / mErb[b] + 1e-10f);
			mMeanNorm[b] = x * (1 - kAlpha) + mMeanNorm[b] * kAlpha;
			erb[b] = (x - mMeanNorm[b]) / 40.0f;
		}
		// Shift histories one frame left and append the newest frame.
		std::memmove(mErbIn.data(), mErbIn.data() + kErb, (kHist - 1) * kErb * sizeof(f16));
		for (int b = 0; b < kErb; ++b) mErbIn[(kHist - 1) * kErb + b] = f16(erb[b]);

		f16* re = mSpecIn.data();
		f16* im = mSpecIn.data() + kHist * kDf;
		std::memmove(re, re + kDf, (kHist - 1) * kDf * sizeof(f16));
		std::memmove(im, im + kDf, (kHist - 1) * kDf * sizeof(f16));
		for (int f = 0; f < kDf; ++f) {
			const float mag = std::hypot(s.re[f], s.im[f]);
			mUnitNorm[f] = mag * (1 - kAlpha) + mUnitNorm[f] * kAlpha;
			// A silent bin can decay to zero on hosts that flush subnormal floats.
			const float norm = std::max(mUnitNorm[f], std::numeric_limits<float>::min());
			const float inv = 1.0f / std::sqrt(norm);
			re[(kHist - 1) * kDf + f] = f16(s.re[f] * inv);
			im[(kHist - 1) * kDf + f] = f16(s.im[f] * inv);
		}
	}

	bool runModel() noexcept
	{
		const int in = mStateIdx, out = 1 - mStateIdx;
		for (auto& st : mStates) {
			mArgs[st.posIn].data_ptr = st.buf[in].data();
			mArgs[st.posOut].data_ptr = st.buf[out].data();
		}
		if (BNNSGraphContextExecute(mCtx, nullptr, mArgs.size(), mArgs.data(), mWorkspaceSize,
				static_cast<char*>(mWorkspace)) != 0)
			return false;
		mStateIdx = out;
		return true;
	}

	size_t elements(const char* name) const
	{
		BNNSTensor t{};
		if (BNNSGraphContextGetTensor(mCtx, nullptr, name, true, &t) != 0) return 0;
		size_t n = 1;
		for (int d = 0; d < t.rank; ++d) n *= size_t(t.shape[d]);
		return n;
	}

	// Binds fixed I/O to member arrays and allocates ping-pong buffers for every
	// `<name>_in` / `<name>_out` state pair the graph declares.
	bool bindArguments()
	{
		const size_t n = BNNSGraphGetArgumentCount(mGraph, nullptr);
		if (n == 0 || n > 64) return false;
		std::vector<const char*> names(n);
		if (BNNSGraphGetArgumentNames(mGraph, nullptr, n, names.data()) != 0) return false;
		mArgs.assign(n, bnns_graph_argument_t{});

		struct Fixed {
			const char* name;
			void* data;
			size_t elems;
		};
		const Fixed fixed[] = {
			{ "feat_erb_buf", mErbIn.data(), mErbIn.size() },
			{ "feat_spec_buf", mSpecIn.data(), mSpecIn.size() },
			{ "erb_mask", mMask.data(), mMask.size() },
			{ "df_coefs", mCoefs.data(), mCoefs.size() },
			{ "lsnr", &mLsnr, 1 },
		};
		size_t bound = 0;
		for (const auto& f : fixed) {
			const size_t p = pos(f.name);
			if (p >= n || elements(f.name) != f.elems) return false;
			mArgs[p].data_ptr = f.data;
			mArgs[p].data_ptr_size = f.elems * sizeof(f16);
			++bound;
		}
		for (const char* name : names) {
			std::string_view v(name);
			if (!v.ends_with("_in")) continue;
			const std::string base(v.substr(0, v.size() - 3));
			const std::string outName = base + "_out";
			const size_t pin = pos(name), pout = pos(outName.c_str());
			const size_t elems = elements(name);
			if (pin >= n || pout >= n || elems == 0 || elements(outName.c_str()) != elems) return false;
			State st;
			st.posIn = pin;
			st.posOut = pout;
			for (auto& b : st.buf) b.assign(elems, f16(0));
			mArgs[pin].data_ptr_size = mArgs[pout].data_ptr_size = elems * sizeof(f16);
			mStates.push_back(std::move(st));
			bound += 2;
		}
		return bound == n;
	}

	void applyMask(Spectrum& s) const noexcept
	{
		int bin = 0;
		for (int b = 0; b < kErb; ++b) {
			const float g = float(mMask[b]);
			for (int j = 0; j < mErb[b]; ++j, ++bin) {
				s.re[bin] *= g;
				s.im[bin] *= g;
			}
		}
	}

	// Low bins: complex FIR over the 5-frame window ending at the newest frame
	// (2 past, target, 2 lookahead for the standard model; 4 past + target for low-latency).
	void deepFilter(Spectrum& s) const noexcept
	{
		for (int f = 0; f < kDf; ++f) {
			float accRe = 0, accIm = 0;
			for (int o = 0; o < kOrder; ++o) {
				const Spectrum& x = frame(o);
				const float cr = float(mCoefs[(o * kDf + f) * 2]);
				const float ci = float(mCoefs[(o * kDf + f) * 2 + 1]);
				accRe += x.re[f] * cr - x.im[f] * ci;
				accIm += x.re[f] * ci + x.im[f] * cr;
			}
			s.re[f] = accRe;
			s.im[f] = accIm;
		}
	}

	// DSP state
	std::array<int, kErb> mErb{};
	std::array<float, kFft> mWindow{}, mBufRe{}, mBufIm{}, mSpecRe{}, mSpecIm{};
	std::array<float, kHop> mAnalysisMem{}, mSynthesisMem{};
	std::array<float, kErb> mMeanNorm{};
	std::array<float, kDf> mUnitNorm{};
	std::array<Spectrum, kOrder> mRing{};
	Spectrum mEnh{};
	int mRingHead = 0, mFrames = 0, mSkip = 0;
	float mLim = -1.0f;
	vDSP_DFT_Setup mFwd = nullptr, mInv = nullptr;

	// Model I/O (fp16)
	std::array<f16, kHist * kErb> mErbIn{};
	std::array<f16, 2 * kHist * kDf> mSpecIn{};
	std::array<f16, kErb> mMask{};
	std::array<f16, kOrder * kDf * 2> mCoefs{};
	f16 mLsnr = 0;
	struct State {
		size_t posIn = 0, posOut = 0;
		std::array<std::vector<f16>, 2> buf; // ping-pong: [mStateIdx] in, [1 - mStateIdx] out
	};
	std::vector<State> mStates;
	int mStateIdx = 0;
	int mLookahead = 2;

	// BNNS
	bnns_graph_t mGraph{};
	bnns_graph_context_t mCtx{};
	std::vector<bnns_graph_argument_t> mArgs;
	void* mWorkspace = nullptr;
	size_t mWorkspaceSize = 0;
};

} // namespace

std::unique_ptr<Engine> makeBnnsEngine(const std::string& modelDir, int lookahead, float attenDb)
{
	if (modelDir.empty()) return nullptr;
	auto e = std::make_unique<BnnsEngine>();
	if (!e->init(modelDir, lookahead, attenDb)) return nullptr;
	return e;
}

} // namespace dfau
