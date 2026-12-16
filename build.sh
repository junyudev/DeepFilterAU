#!/bin/zsh
# Builds DeepFilterAU.component into build/ and (with --install) copies it to
# ~/Library/Audio/Plug-Ins/Components. Usage: ./build.sh [--install]
set -euo pipefail
cd "${0:A:h}"

VERSION=$(cat VERSION)
SDK=third_party/AudioUnitSDK
OUT=build
BUNDLE=$OUT/DeepFilterAU.component
CXXFLAGS=(-std=c++23 -O2 -arch arm64 -mmacosx-version-min=15.0 -fvisibility=hidden -Wall -Wextra
  -Wno-unused-parameter -I$SDK/include)

# name|subtype|description — one AU component per model.
COMPONENTS=(
  "DeepFilterNet: DFN3|dfn3|DeepFilterNet3 speech denoiser, 40 ms latency"
  "DeepFilterNet: DFN3 Low Latency|dfnl|DeepFilterNet3 low-latency speech denoiser, 20 ms latency"
)

mkdir -p $OUT/obj
objs=()
for src in $SDK/src/AudioUnitSDK/{AUBase,AUBuffer,AUBufferAllocator,AUEffectBase,AUInputElement,AUOutputElement,AUPlugInDispatch,AUScopeElement,ComponentBase}.cpp au/*.cpp; do
  obj=$OUT/obj/${${src:t}%.cpp}.o
  clang++ $CXXFLAGS -c $src -o $obj
  objs+=$obj
done

rm -rf $BUNDLE
mkdir -p $BUNDLE/Contents/{MacOS,Resources}
clang++ -bundle -arch arm64 -mmacosx-version-min=15.0 $objs \
  -framework AudioToolbox -framework CoreAudio -framework CoreFoundation -framework Accelerate \
  -Wl,-exported_symbol,_DeepFilterAUFactory -o $BUNDLE/Contents/MacOS/DeepFilterAU

entries=""
for c in $COMPONENTS; do
  IFS='|' read -r name subtype desc <<< "$c"
  entries+="		<dict>
			<key>name</key><string>$name</string>
			<key>description</key><string>$desc</string>
			<key>factoryFunction</key><string>DeepFilterAUFactory</string>
			<key>manufacturer</key><string>DfNt</string>
			<key>subtype</key><string>$subtype</string>
			<key>type</key><string>aufx</string>
			<key>version</key><integer>$(( ${VERSION%%.*} * 65536 + ${${VERSION#*.}%%.*} * 256 + ${VERSION##*.} ))</integer>
			<key>sandboxSafe</key><true/>
		</dict>
"
done
python3 - au/Info.plist $BUNDLE/Contents/Info.plist "$VERSION" "$entries" <<'EOF'
import sys
src, dst, ver, comps = sys.argv[1:5]
open(dst, "w").write(open(src).read().replace("@VERSION@", ver).replace("@COMPONENTS@", comps.rstrip()))
EOF
for m in models/*.mlpackage; do
  xcrun coremlcompiler compile $m $BUNDLE/Contents/Resources/ >/dev/null
done
codesign --force --sign - $BUNDLE
echo "built $BUNDLE ($VERSION)"

# Offline test host (see README › Testing).
mkdir -p $OUT/tools
clang++ -std=c++20 -O2 -arch arm64 -mmacosx-version-min=15.0 tools/aubench.cpp \
  -framework AudioToolbox -framework CoreFoundation -o $OUT/tools/aubench

if [[ ${1:-} == --install ]]; then
  DEST=~/Library/Audio/Plug-Ins/Components
  rm -rf $DEST/DeepFilterAU.component
  cp -R $BUNDLE $DEST/
  killall -9 AudioComponentRegistrar 2>/dev/null || true
  echo "installed to $DEST"
fi
