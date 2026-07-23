#include <Wire.h>
#include <LiquidCrystal_I2C.h>
#include <WiFi.h>
#include <ThingSpeak.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>

// -------- Wi-Fi & Server Settings --------
const char* ssid = "HimajaKrishna";
const char* password = "Himaja@07";

unsigned long channelID = 3314471;           // Your ThingSpeak channel ID
const char* writeAPIKey = "YYRFJENULJZZM1XI"; // Your ThingSpeak write API key

const char* flaskServerUrl = "http://192.168.x.x:5000/api/lcd-status"; // Update with your PC's IP
// Get your PC's IP: Open cmd > ipconfig > look for IPv4 Address (usually 192.168.x.x)

WiFiClient client;
HTTPClient http;

// -------- LCD Setup --------
LiquidCrystal_I2C lcd(0x27, 16, 2); // Adjust 0x27 if needed

// -------- Pin Definitions --------
int dustLED = 2;       // Dust sensor LED
int dustPin = 32;      // ADC1 pin
int No2 = 33;          // ADC1 pin
int co2 = 34;          // ADC1 pin
int ch4 = 35;          // ADC1 pin
int buz = 15;          // Buzzer
int cnt = 0;

// -------- Dashboard Data --------
struct DashboardStatus {
  char status;         // 'N' = Normal, 'A' = Abnormal, 'E' = Error
  int confidence;      // 0-100%
  int dust_val;
  int no2_val;
  int co2_val;
  int ch4_val;
  String timestamp;
} dashboard;

// -------- LCD Display States --------
unsigned long lastFetchTime = 0;
unsigned long lastDisplayToggle = 0;
int displayMode = 0; // 0=Sensors, 1=Status, 2=CO2/CH4
const unsigned long FETCH_INTERVAL = 5000;  // Fetch every 5 seconds
const unsigned long DISPLAY_TOGGLE = 4000;  // Toggle display every 4 seconds

void setup() {
  Serial.begin(115200);
  delay(1000);
  
  // -------- Wi-Fi --------
  Serial.println("\n\nStarting WiFi...");
  WiFi.begin(ssid, password);
  
  int attempts = 0;
  while (WiFi.status() != WL_CONNECTED && attempts < 40) {
    delay(500);
    Serial.print(".");
    attempts++;
  }
  
  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("\n✓ Wi-Fi Connected!");
    Serial.print("IP: ");
    Serial.println(WiFi.localIP());
  } else {
    Serial.println("\n✗ Wi-Fi Failed!");
  }
  
  ThingSpeak.begin(client);

  // -------- Pins Setup --------
  pinMode(dustLED, OUTPUT);
  digitalWrite(dustLED, HIGH);   // LED OFF

  pinMode(buz, OUTPUT);
  digitalWrite(buz, LOW);

  pinMode(No2, INPUT);
  pinMode(co2, INPUT);
  pinMode(ch4, INPUT);

  // -------- ADC Settings --------
  analogReadResolution(12);        // 0–4095
  analogSetAttenuation(ADC_11db);  // full 0–3.3V range

  // -------- LCD Setup --------
  lcd.init();
  lcd.backlight();
  lcd.setCursor(0, 0);
  lcd.print("IoT Dashboard");
  lcd.setCursor(0, 1);
  lcd.print("Initializing...");
  delay(2000);
  lcd.clear();
}

void loop() {
  // -------- Gas Readings --------
  int gas = analogRead(No2) / 4;    // scale 0-4095 to ~0-1023
  int co2g = analogRead(co2) / 4;
  int ch4g = analogRead(ch4);

  // -------- Dust Sensor Timing --------
  digitalWrite(dustLED, LOW);      // LED ON
  delayMicroseconds(280);
  int raw = analogRead(dustPin);
  delayMicroseconds(40);
  digitalWrite(dustLED, HIGH);     // LED OFF
  delayMicroseconds(9680);

  // -------- Fetch Dashboard Status (every 5 seconds) --------
  unsigned long currentTime = millis();
  if (currentTime - lastFetchTime >= FETCH_INTERVAL) {
    fetchDashboardStatus();
    lastFetchTime = currentTime;
  }

  // -------- Update LCD Display (rotating views) --------
  if (currentTime - lastDisplayToggle >= DISPLAY_TOGGLE) {
    displayMode = (displayMode + 1) % 3;
    lastDisplayToggle = currentTime;
  }
  
  updateLCDDisplay(raw, gas, co2g, ch4g);

  // -------- Buzzer Control --------
  if (raw > 3000 || gas > 150 || co2g > 100 || ch4g > 300) {
    digitalWrite(buz, HIGH);
    delay(500);
  } else {
    digitalWrite(buz, LOW);
  }

  // -------- ThingSpeak Upload --------
  ThingSpeak.setField(1, raw);   // Dust
  ThingSpeak.setField(2, gas);   // NO2
  ThingSpeak.setField(3, co2g);  // CO2
  ThingSpeak.setField(4, ch4g);  // CH4

  int response = ThingSpeak.writeFields(channelID, writeAPIKey);
  if (response == 200) {
    Serial.println("✓ Data sent to ThingSpeak");
  } else {
    Serial.print("✗ ThingSpeak Error: ");
    Serial.println(response);
  }

  delay(2000);
}

// -------- Fetch Dashboard Predictions --------
void fetchDashboardStatus() {
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("⚠ WiFi Disconnected");
    return;
  }

  http.begin(flaskServerUrl);
  http.setTimeout(3000);
  
  int httpCode = http.GET();
  
  if (httpCode == 200) {
    String payload = http.getString();
    
    // Parse JSON
    StaticJsonDocument<256> doc;
    DeserializationError error = deserializeJson(doc, payload);
    
    if (!error) {
      dashboard.status = doc["status"];           // 'N' or 'A'
      dashboard.confidence = doc["conf"];         // 0-100
      dashboard.dust_val = doc["dust"];
      dashboard.no2_val = doc["no2"];
      dashboard.co2_val = doc["co2"];
      dashboard.ch4_val = doc["ch4"];
      dashboard.timestamp = doc["ts"].as<String>();
      
      Serial.print("✓ Dashboard: Status=");
      Serial.print(dashboard.status);
      Serial.print(" Conf=");
      Serial.print(dashboard.confidence);
      Serial.println("%");
    } else {
      Serial.print("✗ JSON Parse Error: ");
      Serial.println(error.c_str());
    }
  } else {
    Serial.print("✗ HTTP Error: ");
    Serial.println(httpCode);
  }
  
  http.end();
}

// -------- Update LCD Display with rotating views --------
void updateLCDDisplay(int dust, int no2, int co2, int ch4) {
  lcd.clear();
  
  switch (displayMode) {
    case 0:
      // View 1: Sensor values (Dust & NO2)
      lcd.setCursor(0, 0);
      lcd.print("D:");
      lcd.print(dust);
      lcd.print(" No2:");
      lcd.print(no2);
      
      lcd.setCursor(0, 1);
      lcd.print("Status:");
      if (dashboard.status == 'N') {
        lcd.print("NORMAL  ");
      } else if (dashboard.status == 'A') {
        lcd.print("ABNORMAL");
      } else {
        lcd.print("--      ");
      }
      break;
      
    case 1:
      // View 2: Confidence & CO2
      lcd.setCursor(0, 0);
      lcd.print("Conf:");
      lcd.print(dashboard.confidence);
      lcd.print("% CO2:");
      lcd.print(co2);
      
      lcd.setCursor(0, 1);
      lcd.print("CH4:");
      lcd.print(ch4);
      lcd.print(" ");
      lcd.print(dashboard.timestamp);
      break;
      
    case 2:
      // View 3: All sensors at a glance
      lcd.setCursor(0, 0);
      lcd.print("D:");
      lcd.print(dust);
      lcd.print(" CO2:");
      lcd.print(co2);
      
      lcd.setCursor(0, 1);
      lcd.print("N:");
      lcd.print(no2);
      lcd.print(" CH:");
      lcd.print(ch4);
      break;
  }
}

// Alternative: Fixed display (uncomment to use instead of rotating)
/*
void updateLCDDisplay(int dust, int no2, int co2, int ch4) {
  lcd.clear();
  
  // Line 1: Dust and NO2
  lcd.setCursor(0, 0);
  lcd.print("D:");
  if (dust < 1000) lcd.print(" ");
  lcd.print(dust);
  lcd.print(" N:");
  if (no2 < 100) lcd.print(" ");
  lcd.print(no2);
  
  // Line 2: Status and Confidence
  lcd.setCursor(0, 1);
  if (dashboard.status == 'N') {
    lcd.print("NORMAL  ");
  } else if (dashboard.status == 'A') {
    lcd.print("ABNORMAL");
  } else {
    lcd.print("LOADING ");
  }
  lcd.print(" ");
  lcd.print(dashboard.confidence);
  lcd.print("%");
}
*/
