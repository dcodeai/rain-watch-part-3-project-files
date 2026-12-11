import json
import math
import heapq
import time
import board
import adafruit_dht
from gpiozero import LED

# ---------- Load the training data ----------
with open("rain_watch_simple_knn.json", "r") as f:
    data = json.load(f)
training_data = data["training_data"]

# ---------- Scaling values from Part 1 (stored in the JSON file) ----------
t_avg = data["t_avg"]
t_std = data["t_std"]
h_avg = data["h_avg"]
h_std = data["h_std"]

def scaling(val, avg, std):
    return (val - avg) / std

# ---------- KNN model ----------
def euclidean_distance(point1, point2):
    return math.sqrt(sum((p1 - p2) ** 2 for p1, p2 in zip(point1, point2)))

def knn_predict(input_data, k=5):
    heap = []
    for data_point in training_data:
        distance = euclidean_distance(input_data, data_point[:-1])
        heapq.heappush(heap, (-distance, data_point[-1]))
        if len(heap) > k:
            heapq.heappop(heap)

    neighbours = sorted((-d, label) for d, label in heap)
    print("Nearest neighbours (distance, label):", neighbours)

    labels = [label for _, label in neighbours]
    output = max(set(labels), key=labels.count)
    return output

# ---------- Hardware ----------
dht_sensor = adafruit_dht.DHT22(board.D4)
led_no = LED(27)    # Green LED – no rain
led_yes = LED(17)   # Red LED – rain

# ---------- Main program ----------
def main():
    input_data = [0, 0, 0, 0, 0, 0]
    # input_data = [temp0, temp1, temp2, humi0, humi1, humi2]

    i = 0
    while i < 3:
        try:
            temperature_celsius = dht_sensor.temperature
            humidity_percent = dht_sensor.humidity
            print("Reading", i + 1, ":", temperature_celsius, "°C,", humidity_percent, "%")
            temperature_celsius = scaling(temperature_celsius, t_avg, t_std)
            humidity_percent = scaling(humidity_percent, h_avg, h_std)
            input_data[i] = temperature_celsius
            input_data[i + 3] = humidity_percent
            i = i + 1
            if i < 3:
                time.sleep(300)   # 5 minutes before the next reading
        except Exception as e:
            print("Error reading DHT22:", str(e), "- trying again")
            time.sleep(2)

    prediction = knn_predict(input_data, k=5)
    print("Rain prediction:", prediction)

    if prediction == "No":
        while True:
            led_no.on()
            time.sleep(1)
            led_no.off()
            time.sleep(1)
    else:
        while True:
            led_yes.on()
            time.sleep(1)
            led_yes.off()
            time.sleep(1)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Program stopped by user")
    finally:
        led_no.off()
        led_yes.off()
        dht_sensor.exit()
