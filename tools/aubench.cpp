// Offline test host for DeepFilterAU: loads the built bundle in-process (no install),
// renders a WAV through one component with fixed or randomly varying buffer sizes,
// and reports latency, per-callback timing and output sanity.
//
// Usage: aubench <bundle> <subtype> <in.wav> <out.wav> [--block N|random] [--atten dB]
//                [--nan-at SAMPLE] [--channels 1|2]
#include <AudioToolbox/AudioToolbox.h>
#include <CoreFoundation/CoreFoundation.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/thread_policy.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static void check(OSStatus s, const char* what)
{
	if (s != noErr) {
		std::fprintf(stderr, "%s failed: %d\n", what, static_cast<int>(s));
		std::exit(1);
	}
}

static OSType fourcc(const char* s) { return (OSType(s[0]) << 24) | (OSType(s[1]) << 16) | (OSType(s[2]) << 8) | OSType(s[3]); }

static AudioStreamBasicDescription floatFormat(UInt32 ch)
{
	AudioStreamBasicDescription f{};
	f.mSampleRate = 48000;
	f.mFormatID = kAudioFormatLinearPCM;
	f.mFormatFlags = UInt32(kAudioFormatFlagsNativeFloatPacked) | UInt32(kAudioFormatFlagIsNonInterleaved);
	f.mBytesPerPacket = f.mBytesPerFrame = 4;
	f.mFramesPerPacket = 1;
	f.mChannelsPerFrame = ch;
	f.mBitsPerChannel = 32;
	return f;
}

static std::vector<float> readMono(const char* path)
{
	CFURLRef url = CFURLCreateFromFileSystemRepresentation(nullptr, (const UInt8*)path, std::strlen(path), false);
	ExtAudioFileRef f;
	check(ExtAudioFileOpenURL(url, &f), "open input");
	auto fmt = floatFormat(1);
	check(ExtAudioFileSetProperty(f, kExtAudioFileProperty_ClientDataFormat, sizeof fmt, &fmt), "client fmt");
	std::vector<float> out;
	std::vector<float> buf(8192);
	for (;;) {
		AudioBufferList abl{ 1, { { 1, UInt32(buf.size() * 4), buf.data() } } };
		UInt32 n = UInt32(buf.size());
		check(ExtAudioFileRead(f, &n, &abl), "read");
		if (n == 0) break;
		out.insert(out.end(), buf.begin(), buf.begin() + n);
	}
	ExtAudioFileDispose(f);
	CFRelease(url);
	return out;
}

static void writeMono(const char* path, const std::vector<float>& x)
{
	CFURLRef url = CFURLCreateFromFileSystemRepresentation(nullptr, (const UInt8*)path, std::strlen(path), false);
	AudioStreamBasicDescription file = floatFormat(1);
	file.mFormatFlags = kAudioFormatFlagsNativeFloatPacked;
	ExtAudioFileRef f;
	check(ExtAudioFileCreateWithURL(url, kAudioFileWAVEType, &file, nullptr, kAudioFileFlags_EraseFile, &f), "create output");
	auto fmt = floatFormat(1);
	check(ExtAudioFileSetProperty(f, kExtAudioFileProperty_ClientDataFormat, sizeof fmt, &fmt), "client fmt");
	AudioBufferList abl{ 1, { { 1, UInt32(x.size() * 4), const_cast<float*>(x.data()) } } };
	check(ExtAudioFileWrite(f, UInt32(x.size()), &abl), "write");
	ExtAudioFileDispose(f);
	CFRelease(url);
}

struct Source {
	const std::vector<float>* x;
	size_t pos = 0;
	size_t nanAt = SIZE_MAX;
};

static OSStatus renderInput(void* ref, AudioUnitRenderActionFlags*, const AudioTimeStamp*, UInt32, UInt32 n,
	AudioBufferList* io)
{
	auto* s = static_cast<Source*>(ref);
	for (UInt32 c = 0; c < io->mNumberBuffers; ++c) {
		auto* d = static_cast<float*>(io->mBuffers[c].mData);
		for (UInt32 i = 0; i < n; ++i) {
			const size_t k = s->pos + i;
			d[i] = k < s->x->size() ? (*s->x)[k] : 0.0f;
			if (k == s->nanAt) d[i] = NAN;
		}
	}
	s->pos += n;
	return noErr;
}

int main(int argc, char** argv)
{
	if (argc < 5) {
		std::fprintf(stderr, "usage: aubench <bundle> <subtype> <in.wav> <out.wav> [--block N|random] [--atten dB] [--nan-at N] [--channels C]\n");
		return 2;
	}
	std::string block = "512";
	float atten = -1;
	size_t nanAt = SIZE_MAX;
	UInt32 channels = 2;
	double seconds = 0; // >0: render only this much, paced in real time like a CoreAudio IO thread
	for (int i = 5; i + 1 < argc; i += 2) {
		if (!std::strcmp(argv[i], "--block")) block = argv[i + 1];
		if (!std::strcmp(argv[i], "--atten")) atten = std::atof(argv[i + 1]);
		if (!std::strcmp(argv[i], "--nan-at")) nanAt = std::strtoull(argv[i + 1], nullptr, 10);
		if (!std::strcmp(argv[i], "--channels")) channels = UInt32(std::atoi(argv[i + 1]));
		if (!std::strcmp(argv[i], "--paced")) seconds = std::atof(argv[i + 1]);
	}

	// Load the bundle in-process and register its factory under the requested subtype.
	CFURLRef burl = CFURLCreateFromFileSystemRepresentation(nullptr, (const UInt8*)argv[1], std::strlen(argv[1]), true);
	CFBundleRef bundle = CFBundleCreate(nullptr, burl);
	if (!bundle || !CFBundleLoadExecutable(bundle)) {
		std::fprintf(stderr, "cannot load bundle\n");
		return 1;
	}
	auto factory = (AudioComponentFactoryFunction)CFBundleGetFunctionPointerForName(bundle, CFSTR("DeepFilterAUFactory"));
	AudioComponentDescription desc{ kAudioUnitType_Effect, fourcc(argv[2]), fourcc("DfNt"), 0, 0 };
	AudioComponent comp = AudioComponentRegister(&desc, CFSTR("DfNt: test"), 1, factory);
	AudioUnit au;
	check(AudioComponentInstanceNew(comp, &au), "instantiate");

	const UInt32 maxFrames = 4096;
	auto fmt = floatFormat(channels);
	check(AudioUnitSetProperty(au, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input, 0, &fmt, sizeof fmt), "in fmt");
	check(AudioUnitSetProperty(au, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Output, 0, &fmt, sizeof fmt), "out fmt");
	check(AudioUnitSetProperty(au, kAudioUnitProperty_MaximumFramesPerSlice, kAudioUnitScope_Global, 0, &maxFrames, sizeof maxFrames), "max frames");

	const std::vector<float> x = readMono(argv[3]);
	Source src{ &x, 0, nanAt };
	AURenderCallbackStruct cb{ renderInput, &src };
	check(AudioUnitSetProperty(au, kAudioUnitProperty_SetRenderCallback, kAudioUnitScope_Input, 0, &cb, sizeof cb), "callback");
	if (atten >= 0) check(AudioUnitSetParameter(au, 0, kAudioUnitScope_Global, 0, atten, 0), "atten");

	uint64_t t0 = mach_absolute_time();
	check(AudioUnitInitialize(au), "initialize");
	mach_timebase_info_data_t tb;
	mach_timebase_info(&tb);
	auto ms = [&](uint64_t d) { return double(d) * tb.numer / tb.denom / 1e6; };
	std::printf("init_ms %.1f\n", ms(mach_absolute_time() - t0));

	Float64 latency = 0;
	UInt32 sz = sizeof latency;
	AudioUnitGetProperty(au, kAudioUnitProperty_Latency, kAudioUnitScope_Global, 0, &latency, &sz);
	std::printf("latency_samples %.0f (%.2f ms)\n", latency * 48000, latency * 1000);

	// Render on a time-constraint (real-time) thread like a CoreAudio IO thread does.
	{
		mach_timebase_info_data_t t;
		mach_timebase_info(&t);
		const double toAbs = double(t.denom) / t.numer * 1e6; // ms -> abs ticks
		thread_time_constraint_policy_data_t pol{ uint32_t(10.7 * toAbs), uint32_t(3 * toAbs), uint32_t(10.7 * toAbs), 1 };
		thread_policy_set(mach_thread_self(), THREAD_TIME_CONSTRAINT_POLICY, (thread_policy_t)&pol,
			THREAD_TIME_CONSTRAINT_POLICY_COUNT);
	}
	std::mt19937 rng(7);
	std::uniform_int_distribution<UInt32> dist(1, maxFrames);
	std::vector<std::vector<float>> obuf(channels, std::vector<float>(maxFrames));
	std::vector<float> y;
	y.reserve(x.size() + maxFrames);
	std::vector<double> perCall, perSec;
	AudioTimeStamp ts{};
	ts.mFlags = kAudioTimeStampSampleTimeValid;
	const size_t total = seconds > 0 ? size_t(seconds * 48000) : x.size() + size_t(latency * 48000) + maxFrames;
	const uint64_t paceStart = mach_absolute_time();
	const double ticksPerSample = 1e9 / 48000.0 * tb.denom / tb.numer;
	while (y.size() < total) {
		const UInt32 n = block == "random" ? dist(rng) : UInt32(std::atoi(block.c_str()));
		struct {
			AudioBufferList abl;
			AudioBuffer more[1];
		} out{};
		out.abl.mNumberBuffers = channels;
		for (UInt32 c = 0; c < channels; ++c) out.abl.mBuffers[c] = { 1, n * 4, obuf[c].data() };
		AudioUnitRenderActionFlags flags = 0;
		const uint64_t a = mach_absolute_time();
		check(AudioUnitRender(au, &flags, &ts, 0, n, &out.abl), "render");
		const double d = ms(mach_absolute_time() - a);
		perCall.push_back(d);
		perSec.push_back(d / (n / 48.0)); // fraction of the buffer's real-time budget
		ts.mSampleTime += n;
		if (seconds > 0) mach_wait_until(paceStart + uint64_t(ts.mSampleTime * ticksPerSample));
		y.insert(y.end(), obuf[0].begin(), obuf[0].begin() + n);
	}
	y.resize(std::min(y.size(), total));

	size_t bad = 0;
	float peak = 0;
	for (float v : y) {
		if (!std::isfinite(v)) ++bad;
		else peak = std::max(peak, std::fabs(v));
	}
	auto pct = [](std::vector<double> v, double p) {
		std::sort(v.begin(), v.end());
		return v[std::min(v.size() - 1, size_t(p * v.size()))];
	};
	std::printf("calls %zu  callback_ms mean %.3f p99 %.3f max %.3f\n", perCall.size(),
		[&] { double s = 0; for (double d : perCall) s += d; return s / perCall.size(); }(), pct(perCall, 0.99),
		pct(perCall, 1.0));
	std::printf("budget_used p50 %.1f%% p99 %.1f%% max %.1f%%\n", 100 * pct(perSec, 0.5), 100 * pct(perSec, 0.99),
		100 * pct(perSec, 1.0));
	std::printf("nonfinite %zu  peak %.3f\n", bad, peak);
	const size_t worst = size_t(std::max_element(perCall.begin(), perCall.end()) - perCall.begin());
	std::printf("slowest call #%zu (%.3f ms); slowest after warm-up (#10+) %.3f ms\n", worst, perCall[worst],
		perCall.size() > 10 ? *std::max_element(perCall.begin() + 10, perCall.end()) : 0.0);
	if (seconds == 0) writeMono(argv[4], y);
	AudioUnitUninitialize(au);
	AudioComponentInstanceDispose(au);
	return 0;
}
