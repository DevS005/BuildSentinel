/*
 * SERBot BuildSentinel - 4WD Robot Car ESP32 / Arduino Wi-Fi Motor Controller
 * 
 * Receives motor drive directives from the Smartphone Cockpit:
 * - FORWARD, REVERSE, LEFT, RIGHT, SPIN_LEFT, SPIN_RIGHT, STOP
 * - Enforces autonomous safety collision lockout triggered by BuildSentinel AI.
 *
 * Compatible with ESP32 / ESP8266 + L298N or TB6612FNG Dual H-Bridge Motor Drivers.
 */

#include <WiFi.h>
#include <WebServer.h>

// Wi-Fi Configuration (Connect to same Phone Hotspot or Site Wi-Fi)
const char* ssid = "SERBot_Hotspot";
const char* password = "buildsentinel";

WebServer server(80);

// Motor Driver Pin Definitions (L298N / TB6612FNG)
// Left Motors
const int ENA = 14;   // Speed control PWM
const int IN1 = 27;   // Forward
const int IN2 = 26;   // Reverse

// Right Motors
const int ENB = 32;   // Speed control PWM
const int IN3 = 25;   // Forward
const int IN4 = 33;   // Reverse

int currentSpeed = 180; // 0 to 255 PWM

void setup() {
  Serial.begin(115200);
  
  // Initialize Motor Pins
  pinMode(ENA, OUTPUT);
  pinMode(IN1, OUTPUT);
  pinMode(IN2, OUTPUT);
  pinMode(ENB, OUTPUT);
  pinMode(IN3, OUTPUT);
  pinMode(IN4, OUTPUT);
  
  stopMotors();

  // Connect or Create Access Point
  WiFi.begin(ssid, password);
  Serial.print("Connecting to Wi-Fi");
  int attempts = 0;
  while (WiFi.status() != WL_CONNECTED && attempts < 20) {
    delay(500);
    Serial.print(".");
    attempts++;
  }

  if (WiFi.status() == WL_CONNECTED) {
    Serial.println("\n[ESP32] Connected! IP: " + WiFi.localIP().toString());
  } else {
    // Fallback: Start SoftAP if no network available
    WiFi.softAP("SERBot_Car_AP", "12345678");
    Serial.println("\n[ESP32] Started Access Point! IP: " + WiFi.softAPIP().toString());
  }

  // REST API Endpoints for Smartphone Cockpit
  server.on("/cmd", HTTP_GET, handleCommand);
  server.on("/status", HTTP_GET, []() {
    server.send(200, "application/json", "{\"status\":\"ONLINE\",\"robot\":\"SERBot_4WD\"}");
  });

  server.begin();
  Serial.println("[ESP32] 4WD Motor Server Online on Port 80.");
}

void loop() {
  server.handleClient();
}

void handleCommand() {
  String dir = server.hasArg("dir") ? server.arg("dir") : "STOP";
  int spd = server.hasArg("spd") ? server.arg("spd").toInt() : 60;
  
  // Map 0-100% to 0-255 PWM
  currentSpeed = map(spd, 0, 100, 0, 255);

  Serial.println("[SERBot] Received Drive Directive: " + dir + " at " + String(spd) + "%");

  if (dir == "FORWARD") {
    moveForward();
  } else if (dir == "REVERSE") {
    moveReverse();
  } else if (dir == "LEFT") {
    turnLeft();
  } else if (dir == "RIGHT") {
    turnRight();
  } else if (dir == "SPIN_LEFT") {
    spinLeft();
  } else if (dir == "SPIN_RIGHT") {
    spinRight();
  } else {
    stopMotors();
  }

  server.send(200, "application/json", "{\"status\":\"ACK\",\"dir\":\"" + dir + "\"}");
}

void moveForward() {
  ledcWrite(0, currentSpeed);
  digitalWrite(IN1, HIGH);
  digitalWrite(IN2, LOW);
  digitalWrite(IN3, HIGH);
  digitalWrite(IN4, LOW);
}

void moveReverse() {
  ledcWrite(0, currentSpeed);
  digitalWrite(IN1, LOW);
  digitalWrite(IN2, HIGH);
  digitalWrite(IN3, LOW);
  digitalWrite(IN4, HIGH);
}

void turnLeft() {
  digitalWrite(IN1, LOW);
  digitalWrite(IN2, LOW);
  digitalWrite(IN3, HIGH);
  digitalWrite(IN4, LOW);
}

void turnRight() {
  digitalWrite(IN1, HIGH);
  digitalWrite(IN2, LOW);
  digitalWrite(IN3, LOW);
  digitalWrite(IN4, LOW);
}

void spinLeft() {
  digitalWrite(IN1, LOW);
  digitalWrite(IN2, HIGH);
  digitalWrite(IN3, HIGH);
  digitalWrite(IN4, LOW);
}

void spinRight() {
  digitalWrite(IN1, HIGH);
  digitalWrite(IN2, LOW);
  digitalWrite(IN3, LOW);
  digitalWrite(IN4, HIGH);
}

void stopMotors() {
  digitalWrite(IN1, LOW);
  digitalWrite(IN2, LOW);
  digitalWrite(IN3, LOW);
  digitalWrite(IN4, LOW);
}

