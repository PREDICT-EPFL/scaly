# Points EGL, GBM and Mesa at the unpacked packages in ./sysroot. Source it from the folder that holds them.
R=$PWD/sysroot/usr; A=$R/lib/aarch64-linux-gnu
export LD_LIBRARY_PATH=$A:$A/libproxy LIBGL_DRIVERS_PATH=$A/dri GBM_BACKENDS_PATH=$A/gbm __EGL_VENDOR_LIBRARY_DIRS=$R/share/glvnd/egl_vendor.d
R2=$PWD/sysroot2; A2=$R2/usr/lib/aarch64-linux-gnu
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$A2 PATH=$PATH:$R2/usr/bin
export VK_ICD_FILENAMES=$R2/panfrost_icd.json PAN_I_WANT_A_BROKEN_VULKAN_DRIVER=1
export OCL_ICD_VENDORS=$A2/libRusticlOpenCL.so.1 RUSTICL_ENABLE=panfrost CLC_PATH=$R2/usr/lib/clc
