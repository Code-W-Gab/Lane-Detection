/*
  Lane robot wireless motor controller for classic ESP32 DevKit and L298N.
  First upload and test /status with ALL motor-driver wires disconnected.
  Private LAN only. No port forwarding. No motor movement until POST /arm.
  A nonzero drive request expires after 400 ms without a fresh request.
  PWM values represent requested power, not measured speed.
*/
#include <Arduino.h>
#include <WiFi.h>
#include <WebServer.h>

const char* SSID = "YOUR_WIFI_NAME";
const char* PASSWORD = "YOUR_WIFI_PASSWORD";

constexpr int ENA = 25;
constexpr int IN1 = 26;
constexpr int IN2 = 27;
constexpr int ENB = 33;
constexpr int IN3 = 18;
constexpr int IN4 = 19;
constexpr int MAX_PWM = 170;
constexpr uint32_t LEASE_MS = 400;

WebServer server(80);
portMUX_TYPE commandMux = portMUX_INITIALIZER_UNLOCKED;

struct Command {
  bool armed;
  int left;
  int right;
  uint32_t updated;
};
Command command = {false, 0, 0, 0};

void stopAndDisarm() {
  portENTER_CRITICAL(&commandMux);
  command = {false, 0, 0, 0};
  portEXIT_CRITICAL(&commandMux);
}

void writeSide(int en, int a, int b, int duty) {
  if (duty == 0) {
    analogWrite(en, 0);
    digitalWrite(a, LOW);
    digitalWrite(b, LOW);
  } else {
    digitalWrite(a, HIGH);
    digitalWrite(b, LOW);
    analogWrite(en, duty);
  }
}

// Run separately from the HTTP server so a slow client cannot hold motion.
void motorTask(void*) {
  int appliedLeft = 0;
  int appliedRight = 0;
  for (;;) {
    bool connected = WiFi.status() == WL_CONNECTED;
    Command current;
    portENTER_CRITICAL(&commandMux);
    uint32_t now = millis();
    if (!connected ||
        ((command.left != 0 || command.right != 0) &&
         (uint32_t)(now - command.updated) >= LEASE_MS)) {
      command = {false, 0, 0, 0};
    }
    current = command;
    portEXIT_CRITICAL(&commandMux);
    int left = current.armed ? current.left : 0;
    int right = current.armed ? current.right : 0;
    if (left != appliedLeft) {
      writeSide(ENA, IN1, IN2, left);
      appliedLeft = left;
    }
    if (right != appliedRight) {
      writeSide(ENB, IN3, IN4, right);
      appliedRight = right;
    }
    vTaskDelay(pdMS_TO_TICKS(10));
  }
}

bool readDuty(const char* name, int& duty) {
  if (!server.hasArg(name)) return false;
  String s = server.arg(name);
  if (s.length() == 0 || s.length() > 3) return false;
  int value = 0;
  for (unsigned int i = 0; i < s.length(); ++i) {
    if (s[i] < '0' || s[i] > '9') return false;
    value = value * 10 + s[i] - '0';
  }
  if (value > MAX_PWM) return false;
  duty = value;
  return true;
}

void statusReply() {
  Command current;
  portENTER_CRITICAL(&commandMux);
  current = command;
  portEXIT_CRITICAL(&commandMux);
  char response[160];
  snprintf(response, sizeof(response),
    "{\"connected\":%s,\"armed\":%s,\"left\":%d,\"right\":%d,\"timeout_ms\":%lu,\"max_pwm\":%d}",
    WiFi.status() == WL_CONNECTED ? "true" : "false",
    current.armed ? "true" : "false", current.left, current.right,
    (unsigned long)LEASE_MS, MAX_PWM);
  server.sendHeader("Cache-Control", "no-store");
  server.send(200, "application/json", response);
}

void setup() {
  Serial.begin(115200);
  const int pins[] = {ENA, ENB, IN1, IN2, IN3, IN4};
  for (int p : pins) {
    pinMode(p, OUTPUT);
    digitalWrite(p, LOW);
  }
  analogWrite(ENA, 0);
  analogWrite(ENB, 0);

  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.begin(SSID, PASSWORD);

  if (xTaskCreate(motorTask, "motor", 4096, nullptr, 2, nullptr) != pdPASS) {
    Serial.println("Motor safety task failed. Controller disabled.");
    while (true) delay(1000);
  }

  server.on("/", HTTP_GET, []() {
    server.send(200, "text/plain", "Lane Robot Controller - use /status to check connection.");
  });
  server.on("/status", HTTP_GET, statusReply);
  server.on("/arm", HTTP_POST, []() {
    if (WiFi.status() != WL_CONNECTED) {
      stopAndDisarm();
      server.send(503, "text/plain", "Wi-Fi disconnected");
      return;
    }
    uint32_t now = millis();
    portENTER_CRITICAL(&commandMux);
    command = {true, 0, 0, now};
    portEXIT_CRITICAL(&commandMux);
    statusReply();
  });
  server.on("/stop", HTTP_POST, []() {
    stopAndDisarm();
    statusReply();
  });
  server.on("/drive", HTTP_POST, []() {
    int left, right;
    if (!readDuty("left", left) || !readDuty("right", right)) {
      stopAndDisarm();
      server.send(400, "text/plain", "Invalid PWM. Supply left and right, each 0 to 170.");
      return;
    }
    if (WiFi.status() != WL_CONNECTED) {
      stopAndDisarm();
      server.send(503, "text/plain", "Wi-Fi disconnected");
      return;
    }
    uint32_t now = millis();
    bool accepted;
    portENTER_CRITICAL(&commandMux);
    accepted = command.armed;
    if (accepted) command = {true, left, right, now};
    portEXIT_CRITICAL(&commandMux);
    if (!accepted) {
      server.send(409, "text/plain", "Disarmed. POST /arm explicitly.");
      return;
    }
    statusReply();
  });
  server.onNotFound([]() {
    server.send(404, "text/plain", "Unknown endpoint");
  });
  server.begin();
  Serial.println("Connecting to Wi-Fi...");
}

void loop() {
  static bool wasConnected = false;
  bool connected = WiFi.status() == WL_CONNECTED;
  if (connected) {
    if (!wasConnected) {
      Serial.print("ESP32 IP address: ");
      Serial.println(WiFi.localIP());
      Serial.print("Status URL: http://");
      Serial.print(WiFi.localIP());
      Serial.println("/status");
    }
    server.handleClient();
  } else if (wasConnected) {
    stopAndDisarm();
    Serial.println("Wi-Fi lost. Stopped and disarmed.");
  }
  wasConnected = connected;
  delay(5);
}
