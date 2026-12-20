// Regression test for per-bin underflow on audio threads that flush subnormals.
#include "../au/Engine.h"

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdio>

int main()
{
	auto engine = dfau::makeBnnsEngine(
		"build/DeepFilterAU.component/Contents/Resources/DeepFilterNet3.mlmodelc", 2, 20.0f);
	if (!engine || std::fesetenv(FE_DFL_DISABLE_DENORMS_ENV) != 0) return 2;

	// A Nyquist tone keeps the signal above the silence gate while DC stays exactly zero.
	// At 100 hops/s the running normalization reaches the float floor in about 80 s.
	std::array<float, 480> in{}, out{};
	for (size_t i = 0; i < in.size(); ++i) in[i] = i % 2 ? 0.002f : -0.002f;
	for (int hop = 0; hop < 9000; ++hop) {
		const float snr = engine->process(in.data(), out.data());
		if (std::isfinite(snr) && std::all_of(out.begin(), out.end(), [](float v) { return std::isfinite(v); }))
			continue;
		std::fprintf(stderr, "Non-finite result at hop %d\n", hop);
		return 1;
	}
}
