// DeepFilterNet3 noise suppression as an AUv2 effect.
//
// One binary serves two components; the component subtype picks the model. Both run on
// Apple BNNSGraph, allocation-free on the audio thread:
//   'dfn3'  DeepFilterNet3              30 ms model delay (40 ms reported latency)
//   'dfnl'  DeepFilterNet3 low-latency  10 ms model delay (20 ms reported latency)
//
// Audio is summed to mono, processed in 480-sample hops, and written to every output channel.
// The output FIFO is primed with one hop so any host buffer size works without dropouts.
// If inference fails, use latency-matched dry hops while the engine rebuilds its history.
#include <AudioUnitSDK/AUEffectBase.h>

#include <CoreFoundation/CoreFoundation.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "Engine.h"

namespace {

constexpr Float64 kSampleRate = 48000.0;
constexpr int kHop = 480;
#define kBundleID CFSTR("dev.dfnau.DeepFilterAU")

bool invalidSample(float sample) noexcept
{
	return !std::isfinite(sample) || std::fabs(sample) > 8.0f;
}

enum ParamID : AudioUnitParameterID { kParamAtten = 0, kParamLsnr = 1, kParamReduction = 2 };
constexpr float kDefaultAttenDb = 20.0f;

struct Variant {
	CFStringRef model; // Resources/<model>.mlmodelc
	int lookahead;     // frames of conv/DF lookahead the model was trained with
	int engineDelay() const { return kHop + lookahead * kHop; } // (fft - hop) + lookahead * hop
};

const Variant kStandard{ CFSTR("DeepFilterNet3"), 2 };
const Variant kLowLatency{ CFSTR("DeepFilterNet3-LL"), 0 };

Variant variantFromSubtype(OSType subtype) { return subtype == 'dfnl' ? kLowLatency : kStandard; }

std::string resourcePath(CFStringRef name, CFStringRef ext)
{
	CFBundleRef bundle = CFBundleGetBundleWithIdentifier(kBundleID);
	if (bundle == nullptr) return {};
	CFURLRef url = CFBundleCopyResourceURL(bundle, name, ext, nullptr);
	if (url == nullptr) return {};
	char buf[PATH_MAX] = {};
	const bool ok = CFURLGetFileSystemRepresentation(url, true, reinterpret_cast<UInt8*>(buf), sizeof buf);
	CFRelease(url);
	return ok ? std::string(buf) : std::string();
}

std::unique_ptr<dfau::Engine> makeEngine(const Variant& v, float attenDb)
{
	return dfau::makeBnnsEngine(resourcePath(v.model, CFSTR("mlmodelc")), v.lookahead, attenDb);
}

// Single-producer/single-consumer ring of floats used only on the render thread.
class Ring {
public:
	void allocate(size_t capacity)
	{
		mBuf.assign(capacity, 0.0f);
		mRead = mWrite = mSize = 0;
	}
	void clear() noexcept { mRead = mWrite = mSize = 0; }
	size_t size() const noexcept { return mSize; }
	void push(const float* src, size_t n) noexcept
	{
		for (size_t i = 0; i < n; ++i) {
			mBuf[mWrite] = src[i];
			mWrite = (mWrite + 1) % mBuf.size();
		}
		mSize += n;
	}
	void pushZeros(size_t n) noexcept
	{
		for (size_t i = 0; i < n; ++i) {
			mBuf[mWrite] = 0.0f;
			mWrite = (mWrite + 1) % mBuf.size();
		}
		mSize += n;
	}
	void pop(float* dst, size_t n) noexcept
	{
		for (size_t i = 0; i < n; ++i) {
			dst[i] = mBuf[mRead];
			mRead = (mRead + 1) % mBuf.size();
		}
		mSize -= n;
	}

private:
	std::vector<float> mBuf;
	size_t mRead = 0, mWrite = 0, mSize = 0;
};

class DeepFilterAU final : public ausdk::AUEffectBase {
	using Base = ausdk::AUEffectBase;

public:
	explicit DeepFilterAU(AudioComponentInstance ci) : Base{ ci, false }
	{
		AudioComponentDescription d{};
		AudioComponentGetDescription(AudioComponentInstanceGetComponent(ci), &d);
		mVariant = variantFromSubtype(d.componentSubType);
		// Indexed storage is allocated here, so later (real-time) parameter writes never insert.
		Globals()->UseIndexedParameters(3);
		Globals()->SetParameter(kParamAtten, kDefaultAttenDb);
		Globals()->SetParameter(kParamLsnr, 0.0f);
		Globals()->SetParameter(kParamReduction, 0.0f);
	}

	OSStatus Initialize() override
	{
		if (const OSStatus err = Base::Initialize(); err != noErr) return err;
		// The models are trained at 48 kHz only; at any other rate the unit passes audio
		// through untouched and reports no latency.
		mPassthrough = GetSampleRate() != kSampleRate;
		if (mPassthrough) return noErr;

		const float atten = GetParameter(kParamAtten);
		mEngine = makeEngine(mVariant, atten);
		if (!mEngine || mEngine->hop() != kHop || mEngine->delay() != mVariant.engineDelay()) {
			mEngine.reset();
			return kAudioUnitErr_FailedInitialization;
		}
		mAppliedAtten = atten;

		const size_t maxFrames = GetMaxFramesPerSlice();
		mIn.allocate(kHop);
		mOut.allocate(kHop + maxFrames + kHop);
		mDry.allocate(latencySamples());
		mMono.assign(maxFrames, 0.0f);
		mHopIn.assign(kHop, 0.0f);
		mHopOut.assign(kHop, 0.0f);
		primeFifos();
		return noErr;
	}

	void Cleanup() override
	{
		mEngine.reset();
		Base::Cleanup();
	}

	OSStatus Reset(AudioUnitScope, AudioUnitElement) override
	{
		if (!mEngine) return noErr; // hosts may reset before Initialize; nothing is allocated yet
		mEngine->reset();
		primeFifos();
		return noErr;
	}

	UInt32 SupportedNumChannels(const AUChannelInfo** outInfo) override
	{
		static const AUChannelInfo kInfo[] = { { 1, 1 }, { 2, 2 } };
		if (outInfo != nullptr) *outInfo = kInfo;
		return 2;
	}

	Float64 GetLatency() noexcept AUSDK_RTSAFE override { return mPassthrough ? 0.0 : latencySamples() / kSampleRate; }
	Float64 GetTailTime() noexcept AUSDK_RTSAFE override { return GetLatency(); }
	bool SupportsTail() noexcept AUSDK_RTSAFE override { return true; }

	OSStatus GetParameterInfo(AudioUnitScope scope, AudioUnitParameterID id,
		AudioUnitParameterInfo& info) override
	{
		if (scope != kAudioUnitScope_Global) return kAudioUnitErr_InvalidParameter;
		info.flags = kAudioUnitParameterFlag_IsReadable;
		switch (id) {
		case kParamAtten:
			FillInParameterName(info, CFSTR("Attenuation Limit"), false);
			info.unit = kAudioUnitParameterUnit_Decibels;
			info.minValue = 0.0f;
			info.maxValue = 100.0f;
			info.defaultValue = kDefaultAttenDb;
			info.flags |= kAudioUnitParameterFlag_IsWritable;
			return noErr;
		case kParamLsnr:
			FillInParameterName(info, CFSTR("Speech SNR"), false);
			info.unit = kAudioUnitParameterUnit_Decibels;
			info.minValue = -15.0f;
			info.maxValue = 35.0f;
			info.defaultValue = 0.0f;
			info.flags |= kAudioUnitParameterFlag_MeterReadOnly;
			return noErr;
		case kParamReduction:
			FillInParameterName(info, CFSTR("Noise Removed"), false);
			info.unit = kAudioUnitParameterUnit_Decibels;
			info.minValue = 0.0f;
			info.maxValue = 60.0f;
			info.defaultValue = 0.0f;
			info.flags |= kAudioUnitParameterFlag_MeterReadOnly;
			return noErr;
		default: return kAudioUnitErr_InvalidParameter;
		}
	}

	OSStatus ProcessBufferLists(AudioUnitRenderActionFlags&, const AudioBufferList& in,
		AudioBufferList& out, UInt32 nFrames) noexcept AUSDK_RTSAFE override
	{
		const UInt32 nIn = in.mNumberBuffers;
		const UInt32 nOut = out.mNumberBuffers;
		if (mPassthrough) {
			for (UInt32 c = 0; c < nOut; ++c)
				std::copy_n(static_cast<const float*>(in.mBuffers[std::min(c, nIn - 1)].mData), nFrames,
					static_cast<float*>(out.mBuffers[c].mData));
			return noErr;
		}
		if (nIn == 0 || nOut == 0 || !mEngine || nFrames > mMono.size()) {
			for (UInt32 c = 0; c < nOut; ++c) std::fill_n(static_cast<float*>(out.mBuffers[c].mData), nFrames, 0.0f);
			return noErr;
		}

		// Mono sum of all input channels.
		const float scale = 1.0f / static_cast<float>(nIn);
		float* mono = mMono.data();
		std::fill_n(mono, nFrames, 0.0f);
		for (UInt32 c = 0; c < nIn; ++c) {
			const auto* src = static_cast<const float*>(in.mBuffers[c].mData);
			for (UInt32 i = 0; i < nFrames; ++i) mono[i] += src[i] * scale;
		}
		// Never let upstream garbage reach the model or the dry path.
		for (UInt32 i = 0; i < nFrames; ++i)
			if (invalidSample(mono[i])) mono[i] = 0.0f;

		applyAttenIfChanged();
		UInt32 consumed = 0;
		while (consumed < nFrames) {
			const UInt32 take = std::min<UInt32>(nFrames - consumed, kHop - static_cast<UInt32>(mIn.size()));
			mIn.push(mono + consumed, take);
			consumed += take;
			if (mIn.size() == kHop) runHop();
		}

		auto* dst0 = static_cast<float*>(out.mBuffers[0].mData);
		mOut.pop(dst0, nFrames);
		for (UInt32 c = 1; c < nOut; ++c) std::copy_n(dst0, nFrames, static_cast<float*>(out.mBuffers[c].mData));
		return noErr;
	}

private:
	int latencySamples() const noexcept { return kHop + mVariant.engineDelay(); }

	void primeFifos() noexcept
	{
		mIn.clear();
		mOut.clear();
		mOut.pushZeros(kHop);
		mDry.clear();
		mDry.pushZeros(mVariant.engineDelay());
		mDryHops = 0;
		clearMeters();
	}

	void clearMeters() noexcept
	{
		mReduction = 0.0f;
		SetParameter(kParamLsnr, 0.0f);
		SetParameter(kParamReduction, 0.0f);
	}

	void applyAttenIfChanged() noexcept
	{
		const float atten = GetParameter(kParamAtten);
		if (atten == mAppliedAtten) return;
		mEngine->setAttenLimit(atten);
		mAppliedAtten = atten;
	}

	void runHop() noexcept
	{
		mIn.pop(mHopIn.data(), kHop);
		// Both paths share the output FIFO, including its one hop of extra latency.
		float dry[kHop];
		mDry.push(mHopIn.data(), kHop);
		mDry.pop(dry, kHop);

		const float lsnr = mEngine->process(mHopIn.data(), mHopOut.data());
		if (!std::isfinite(lsnr) || std::any_of(mHopOut.begin(), mHopOut.end(), invalidSample)) {
			mEngine->reset();
			clearMeters();
			// Cover this failure and all startup hops without flushing in-flight audio.
			mDryHops = 1 + mVariant.engineDelay() / kHop;
		}
		if (mDryHops > 0) {
			--mDryHops;
			mOut.push(dry, kHop);
			return;
		}

		mOut.push(mHopOut.data(), kHop);
		float eIn = 1e-12f, eOut = 1e-12f;
		for (int i = 0; i < kHop; ++i) {
			eIn += mHopIn[i] * mHopIn[i];
			eOut += mHopOut[i] * mHopOut[i];
		}
		const float removed = 10.0f * std::log10(eIn / eOut);
		mReduction += 0.2f * (std::clamp(removed, 0.0f, 60.0f) - mReduction);
		SetParameter(kParamLsnr, lsnr);
		SetParameter(kParamReduction, mReduction);
	}

	Variant mVariant = kStandard;
	std::unique_ptr<dfau::Engine> mEngine;
	float mAppliedAtten = kDefaultAttenDb;
	float mReduction = 0.0f;
	int mDryHops = 0;
	bool mPassthrough = false;
	Ring mIn, mOut, mDry;
	std::vector<float> mMono, mHopIn, mHopOut;
};

} // namespace

AUSDK_COMPONENT_ENTRY(ausdk::AUBaseFactory, DeepFilterAU)
