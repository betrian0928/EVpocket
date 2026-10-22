LOCAL_PATH := $(call my-dir)

include $(CLEAR_VARS)
LOCAL_MODULE := ssla_lite
LOCAL_SRC_FILES := ssla_lite_jni.cpp mos_engine.cpp mos_vulkan.cpp dagr_engine.cpp dagr_image_sampling.cpp dagr_image_gpu_prepare.cpp dagr_live_input.cpp dagr_precision_cache.cpp dagr_spatial_store.cpp ResidentRgbSampling.cpp
LOCAL_CPPFLAGS := -std=c++20 -O3 -Wall -Wextra -Werror -Wno-missing-field-initializers -fexceptions
ifeq ($(NDK_DEBUG),1)
LOCAL_CPPFLAGS += -DDAGR_ENABLE_TEST_HOOKS=1
endif
LOCAL_LDLIBS := -landroid -llog -lvulkan
include $(BUILD_SHARED_LIBRARY)
