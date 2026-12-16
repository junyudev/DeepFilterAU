// Denoising engines behind the AU. Each processes exactly one hop per call.
#pragma once
#include <memory>
#include <string>

namespace dfau {

class Engine {
public:
	virtual ~Engine() = default;
	virtual int hop() const = 0;
	// Algorithmic delay in samples between input and output.
	virtual int delay() const = 0;
	// Real-time safe after construction. Returns local SNR in dB, NaN on failure.
	virtual float process(const float* in, float* out) = 0;
	// Real-time safe; takes effect on the next hop.
	virtual void setAttenLimit(float db) = 0;
	// Real-time safe: clears streaming state where the engine can.
	virtual void reset() {}
};

// Apple BNNSGraph runtime for a compiled one-hop Core ML model (*.mlmodelc) exported by
// tools/convert_coreml.py. lookahead: frames of conv/DF lookahead the model was trained with.
std::unique_ptr<Engine> makeBnnsEngine(const std::string& mlmodelc, int lookahead, float attenDb);

} // namespace dfau
