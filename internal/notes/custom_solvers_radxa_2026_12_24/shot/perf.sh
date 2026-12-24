# sourced on the board: full speed for the runs, put back at the end; start each run below 50 C
CP=/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor; OLD=$(cat $CP); echo performance > $CP; trap 'echo $OLD > $CP' EXIT
cool() { for _ in $(seq 40); do [ "$(cat /sys/class/thermal/thermal_zone0/temp)" -lt 50000 ] && break; sleep 1; done; }
state() { echo "   [$(($(cat /sys/class/thermal/thermal_zone0/temp)/1000)) C, $(($(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq)/1000)) MHz]"; }
