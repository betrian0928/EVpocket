APP_ABI := arm64-v8a
APP_PLATFORM := android-24
APP_STL := c++_static
APP_CPPFLAGS := -std=c++20
# The debug variant is what every on-device benchmark and parity test runs, and ndk-build
# would otherwise compile it at -O0. The native code here is arithmetic in tight loops --
# the MOS_S engine is ~300 kFLOP per event -- so -O0 does not measure anything meaningful.
# Optimisation stays off fast-math, which would let the compiler reassociate and break the
# parity the tests depend on.
APP_OPTIM := release
