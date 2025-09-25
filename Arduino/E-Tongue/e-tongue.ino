#include <Wire.h>
#include <Adafruit_TCS34725.h>
#include <OneWire.h>
#include <DallasTemperature.h>

// DS18B20 setup
#define ONE_WIRE_BUS 2
OneWire oneWire(ONE_WIRE_BUS);
DallasTemperature sensors(&oneWire);

// TCS setup
Adafruit_TCS34725 tcs = Adafruit_TCS34725(
    TCS34725_INTEGRATIONTIME_50MS,
    TCS34725_GAIN_4X
);

// Sensor pins
const int pHPin = A0;
const int tdSPin = A1;

bool measurementDone = false;

void setup() {
  Serial.begin(9600);
  Wire.begin();

  sensors.begin();

  if (!tcs.begin()) {
    Serial.println("{\"error\":\"TCS sensor not found\"}");
    while (1);
  }

  Serial.println("{\"status\":\"ETongue ready\"}");
}

void loop() {
  if (!measurementDone) {
    delay(5000); // wait for stable reading
    sendSensorData();
    measurementDone = true; // only one prediction
  }
}

void sendSensorData() {
  // Read pH sensor
  float pHValue = analogRead(pHPin) * (14.0 / 1023.0);

  // Read TDS sensor
  float tdsValue = analogRead(tdSPin) * (1000.0 / 1023.0);

  // Read temperature
  sensors.requestTemperatures();
  float tempC = sensors.getTempCByIndex(0);

  // Read TCS sensor
  uint16_t r, g, b, c;
  tcs.getRawData(&r, &g, &b, &c);

  // Debug: check raw TCS values
  Serial.print("Raw R: "); Serial.println(r);
  Serial.print("Raw G: "); Serial.println(g);
  Serial.print("Raw B: "); Serial.println(b);

  // Normalized taste & chemical values
  float sweet = 0.72;
  float sour = pHValue / 14.0;
  float salty = tdsValue / 1000.0;
  float bitter = 0.35;
  float pungent = 0.25;
  float astringent = 0.50;

  float alkaloids = (r / 65535.0) * 100;
float flavonoids = (g / 65535.0) * 100;
float tannins = (b / 65535.0) * 100;


  // NIR spectrum
  float nir_1 = 0.12;
  float nir_2 = 0.23;
  float nir_3 = 0.31;
  float nir_4 = 0.29;
  float nir_5 = 0.20;

  // Build JSON
  String jsonData = "{\"device_id\":\"ETONGUE_01\",\"timestamp\":\"";
  jsonData += getTimestamp();
  jsonData += "\",\"sensors\":{";
  jsonData += "\"sweet\":" + String(sweet, 4);
  jsonData += ",\"sour\":" + String(sour, 4);
  jsonData += ",\"salty\":" + String(salty, 4);
  jsonData += ",\"bitter\":" + String(bitter, 4);
  jsonData += ",\"pungent\":" + String(pungent, 4);
  jsonData += ",\"astringent\":" + String(astringent, 4);
  jsonData += ",\"pH\":" + String(pHValue, 4);
  jsonData += ",\"tds\":" + String(tdsValue, 4);
  jsonData += ",\"temperature\":" + String(tempC, 4);
  jsonData += ",\"alkaloids\":" + String(alkaloids, 4);
  jsonData += ",\"flavonoids\":" + String(flavonoids, 4);
  jsonData += ",\"tannins\":" + String(tannins, 4);
  jsonData += ",\"nir_1\":" + String(nir_1, 4);
  jsonData += ",\"nir_2\":" + String(nir_2, 4);
  jsonData += ",\"nir_3\":" + String(nir_3, 4);
  jsonData += ",\"nir_4\":" + String(nir_4, 4);
  jsonData += ",\"nir_5\":" + String(nir_5, 4);
  jsonData += "}}";

  Serial.println(jsonData);

  Serial.println("{\"status\":\"Measurement done\"}");
}

String getTimestamp() {
  return "2025-09-25T00:00:00Z";
}
