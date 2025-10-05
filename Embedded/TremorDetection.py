from machine import ADC, Pin
import time
import math

# Setup joystick axes (analog input)
x_axis = ADC(Pin(27))  # VRx
y_axis = ADC(Pin(26))  # VRy

# Setup joystick button (digital input with pull-up)
button = Pin(14, Pin.IN, Pin.PULL_UP)

# Manual standard deviation function
def calc_std(values):
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    return math.sqrt(variance)

# Tremor detection function
def detect_tremor(duration_ms=2000, interval_ms=20):
    x_vals = []
    y_vals = []
    
    print("🕹️ Hold the joystick steady...")
    start_time = time.ticks_ms()

    while time.ticks_diff(time.ticks_ms(), start_time) < duration_ms:
        x_vals.append(x_axis.read_u16())
        y_vals.append(y_axis.read_u16())
        time.sleep_ms(interval_ms)

    # Compute standard deviation
    x_std = calc_std(x_vals)
    y_std = calc_std(y_vals)
    tremor_score = (x_std + y_std) / 2

    print("X STD:", x_std, " | Y STD:", y_std)
    print("🧠 Tremor Score:", tremor_score)

    if tremor_score > 1000:
        print("⚠️ Tremor detected! Possible motor instability.")
    else:
        print("✅ Stable hold detected.")

# Main loop with long-press override
while True:
    if button.value() == 0:  # button pressed
        press_start = time.ticks_ms()
        print("⏳ Button press detected. Hold ≥5s to override, or release to test...")

        # Wait while holding
        while button.value() == 0:
            held_time = time.ticks_diff(time.ticks_ms(), press_start)
            if held_time > 5000:  # held > 5s
                print("🚫 Manual override triggered – test skipped.")
                # Wait for button release before resuming loop
                while button.value() == 0:
                    time.sleep(0.1)
                break  # break out and go back to while True (no test)
            time.sleep(0.1)
        else:
            # This else belongs to the "while button.value()==0"
            # If the loop ended because button was released <5s
            detect_tremor()

        print("\n🕹️ Ready for next input...\n")

    time.sleep(0.1)
