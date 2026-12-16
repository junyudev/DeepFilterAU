#!/bin/zsh
# Builds a RealtimeSanitizer-instrumented copy of the AU and renders a file through
# each variant. Any allocation, lock or blocking syscall inside the render path
# (ProcessBufferLists is [[clang::nonblocking]]) is reported with a stack trace.
# Usage: tools/rtsan.sh <in.wav>   (needs `brew install llvm`; run ./build.sh first)
set -euo pipefail
cd "${0:A:h:h}"
LLVM=/opt/homebrew/opt/llvm
CXX=$LLVM/bin/clang++
SDKPATH=$(xcrun --show-sdk-path)
OUT=build-rtsan
BUNDLE=$OUT/DeepFilterAU.component
FLAGS=(-std=c++23 -O1 -g -arch arm64 -isysroot $SDKPATH -mmacosx-version-min=15.0 -fsanitize=realtime
  -nostdinc++ -isystem $SDKPATH/usr/include/c++/v1 -Ithird_party/AudioUnitSDK/include
  "-DNAN=__builtin_nanf(\"\")" "-DINFINITY=__builtin_inff()")

rm -rf $OUT && mkdir -p $OUT/obj
cp -R build/DeepFilterAU.component $OUT/
objs=()
for src in third_party/AudioUnitSDK/src/AudioUnitSDK/{AUBase,AUBuffer,AUBufferAllocator,AUEffectBase,AUInputElement,AUOutputElement,AUPlugInDispatch,AUScopeElement,ComponentBase}.cpp au/*.cpp; do
  obj=$OUT/obj/${${src:t}%.cpp}.o
  $CXX $FLAGS -c $src -o $obj
  objs+=$obj
done
$CXX -bundle $FLAGS $objs \
  -framework AudioToolbox -framework CoreAudio -framework CoreFoundation -framework Accelerate \
  -o $BUNDLE/Contents/MacOS/DeepFilterAU
codesign --force --sign - $BUNDLE >/dev/null

# The sanitizer runtime must be loaded before the host starts (the AU is dlopen'ed).
RTLIB=$(find $LLVM/lib/clang -name libclang_rt.rtsan_osx_dynamic.dylib | head -1)
for st in dfn3 dfnl; do
  echo "== $st"
  DYLD_INSERT_LIBRARIES=$RTLIB RTSAN_OPTIONS=halt_on_error=false:print_stats_on_exit=true \
    build/tools/aubench $BUNDLE $st $1 /tmp/rtsan_$st.wav --block 512 2>&1 \
    | grep -E "RealtimeSanitizer|Intercepted|Total|calls|nonfinite|error" | sort | uniq -c | sort -rn | head -12
done
