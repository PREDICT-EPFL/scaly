cd /root/hh; . ./perf.sh; for n in 1 2 3 4; do cool; dial/bin/clang_8 time $n 1.5; done; state; du -sh /root/hh /root/mppi; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
