/*
 * GAJAALERT - PIR-GATED ULTRASONIC + AI-CONFIRMED BUZZER & SMS
 * Board: Arduino UNO R4 WiFi
 *
 * WORKFLOW:
 *   1. Standby: Ultrasonic is OFF, buzzer is OFF, Green LED is ON.
 *   2. PIR (D2) detects motion -> activates HC-SR04 ultrasonic scan (15s)
 *      and signals the laptop over USB serial to activate Camera AI recognition.
 *   3. Buzzer (D8) and Emergency Blink LED (D7) ONLY activate when the laptop
 *      confirms the elephant (and optional ultrasonic proximity) and sends "ALERT".
 *      The laptop simultaneously dispatches the SMS alert to the selected phone.
 *
 * PIN MAP (preserved from your working prototype):
 *   HC-SR501 PIR OUT -> D2
 *   Green Safe LED   -> D3
 *   Yellow Warn LED  -> D5
 *   Red Crit LED     -> D6
 *   Emergency Red    -> D7
 *   Passive Buzzer   -> D8 (2000 Hz tone)
 *   HC-SR04 TRIG     -> D9
 *   HC-SR04 ECHO     -> D10
 *   GPS NEO-6M TX    -> D0 (RX1)
 */
 
#include <TinyGPSPlus.h>
 
// ── Pin assignments ──
const int PIR_PIN           = 2;    // HC-SR501 output
const int LED_SAFE          = 3;    // Green
const int LED_WARNING       = 5;    // Yellow
const int LED_CRITICAL      = 6;    // Red
const int LED_EMERGENCY     = 7;    // Emergency blink red (AI ALERT active)
const int BUZZER_PIN        = 8;    // Passive buzzer
const int TRIG_PIN          = 9;    // HC-SR04 trigger
const int ECHO_PIN          = 10;   // HC-SR04 echo
 
// ── Buzzer configuration ──
const bool PASSIVE_BUZZER   = true;
const int BUZZER_FREQUENCY  = 2000;
 
// ── Configurable timing ──
const unsigned long PIR_WARMUP_MS       = 15000;  // 15s warm-up (set 60000 for field stability)
const unsigned long SENSOR_INTERVAL_MS  = 60;     // 60ms pacing between HC-SR04 pings
const unsigned long REPORT_INTERVAL_MS  = 250;    // Send JSON every 250ms
const unsigned long SCAN_WINDOW_MS      = 15000;  // Ultrasonic active 15s after PIR motion
const unsigned long BUZZER_DURATION_MS  = 4000;   // Buzzer on time after laptop ALERT
const unsigned long BLINK_INTERVAL_MS   = 250;    // Emergency/error LED blink interval
 
// Distance zone thresholds (cm)
const float ZONE_NEAR     = 100.0;
const float ZONE_WARNING  = 50.0;
const float ZONE_CRITICAL = 25.0;
 
// ── State variables ──
TinyGPSPlus gps;
int eventId = 0;
bool pirActive = false;
bool pirReportLatch = false;
bool scanActive = false;
unsigned long lastPirHighTime = 0;
unsigned long lastSensorTime = 0;
unsigned long lastReportTime = 0;
unsigned long buzzerStartTime = 0;
unsigned long lastAlertBlinkTime = 0;
unsigned long lastZoneBlinkTime = 0;
bool alertBlinkState = false;
bool zoneBlinkState = false;
bool buzzerOn = false;
bool warmupDone = false;
unsigned long startTime = 0;
 
float currentDistCm = -1.0;
String currentZone = "no_echo";
 
void setup() {
  Serial.begin(9600);
  Serial1.begin(9600);
 
  pinMode(LED_SAFE, OUTPUT);
  pinMode(LED_WARNING, OUTPUT);
  pinMode(LED_CRITICAL, OUTPUT);
  pinMode(LED_EMERGENCY, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);
  pinMode(PIR_PIN, INPUT);
 
  digitalWrite(TRIG_PIN, LOW);
  allOutputsOff();
 
  startTime = millis();
  Serial.println("// GajaAlert starting. PIR warm-up in progress...");
}
 
void loop() {
  unsigned long now = millis();
 
  // 1. Feed GPS data continuously
  while (Serial1.available() > 0) {
    gps.encode(Serial1.read());
  }
 
  // 2. Listen for laptop AI confirmation commands (ALERT / SILENCE)
  handleSerialCommands(now);
 
  // 3. Auto-stop buzzer after configured duration
  if (buzzerOn && (now - buzzerStartTime >= BUZZER_DURATION_MS)) {
    setBuzzer(false);
    digitalWrite(LED_EMERGENCY, LOW);
  }
 
  // 4. Non-blocking PIR warm-up (keeps heartbeats and commands alive)
  if (!warmupDone) {
    if (now - startTime >= PIR_WARMUP_MS) {
      warmupDone = true;
      Serial.println("// PIR warm-up complete. Standby armed.");
      digitalWrite(LED_SAFE, HIGH);
    } else {
      digitalWrite(LED_SAFE, (now / 500) % 2 ? HIGH : LOW);
      if (now - lastReportTime >= REPORT_INTERVAL_MS) {
        lastReportTime = now;
        sendReport(-1.0, "no_echo");
      }
      return;
    }
  }
 
  // 5. Read PIR with rising-edge detection & pulse latch
  bool pirNow = (digitalRead(PIR_PIN) == HIGH);
  bool newMotionEdge = false;
 
  if (pirNow) {
    pirReportLatch = true;
    lastPirHighTime = now;
    if (!pirActive) {
      eventId++;
      scanActive = true;
      newMotionEdge = true;
    }
  }
  pirActive = pirNow;
 
  // 6. Deactivate ultrasonic window 15s after latest PIR motion
  if (scanActive && !pirActive && (now - lastPirHighTime > SCAN_WINDOW_MS)) {
    scanActive = false;
    currentDistCm = -1.0;
    currentZone = "no_echo";
  }
 
  // 7. Only fire HC-SR04 ultrasonic sensor during an active PIR scan window
  if (scanActive || pirActive) {
    if (now - lastSensorTime >= SENSOR_INTERVAL_MS) {
      lastSensorTime = now;
      currentDistCm = readUltrasonic();
      if (currentDistCm > 0) {
        if (currentDistCm <= ZONE_CRITICAL) {
          currentZone = "critical";
        } else if (currentDistCm <= ZONE_WARNING) {
          currentZone = "warning";
        } else if (currentDistCm <= ZONE_NEAR) {
          currentZone = "near";
        } else {
          currentZone = "safe";
        }
      } else {
        currentZone = "no_echo";
      }
      updateZoneLEDs(currentZone, now);
    }
  } else {
    // Standby: ultrasonic OFF, Green Safe LED ON, Buzzer OFF (unless AI ALERT active)
    digitalWrite(LED_SAFE, HIGH);
    digitalWrite(LED_WARNING, LOW);
    digitalWrite(LED_CRITICAL, LOW);
  }
 
  // 8. Blink Emergency Red LED only when laptop AI confirmed ALERT (buzzerOn)
  if (buzzerOn) {
    if (now - lastAlertBlinkTime >= BLINK_INTERVAL_MS) {
      lastAlertBlinkTime = now;
      alertBlinkState = !alertBlinkState;
      digitalWrite(LED_EMERGENCY, alertBlinkState ? HIGH : LOW);
    }
  } else {
    digitalWrite(LED_EMERGENCY, LOW);
  }
 
  // 9. Send telemetry immediately on PIR trigger, or every 250ms
  if (newMotionEdge || (now - lastReportTime >= REPORT_INTERVAL_MS)) {
    lastReportTime = now;
    sendReport(currentDistCm, currentZone);
    pirReportLatch = false;
  }
}
 
void allOutputsOff() {
  digitalWrite(LED_SAFE, LOW);
  digitalWrite(LED_WARNING, LOW);
  digitalWrite(LED_CRITICAL, LOW);
  digitalWrite(LED_EMERGENCY, LOW);
  noTone(BUZZER_PIN);
  digitalWrite(BUZZER_PIN, LOW);
  setBuzzer(false);
}
 
void handleSerialCommands(unsigned long now) {
  while (Serial.available() > 0) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();
    cmd.toUpperCase();
 
    if (cmd == "ALERT") {
      buzzerStartTime = now;
      lastAlertBlinkTime = now;
      alertBlinkState = true;
      digitalWrite(LED_EMERGENCY, HIGH);
      setBuzzer(true);
      Serial.println("// ALERT acknowledged - buzzer ON");
    } else if (cmd == "SILENCE") {
      setBuzzer(false);
      digitalWrite(LED_EMERGENCY, LOW);
      Serial.println("// SILENCE acknowledged - buzzer OFF");
    }
  }
}
 
void setBuzzer(bool enabled) {
  static bool buzzerWasOn = false;
  buzzerOn = enabled;
  if (enabled == buzzerWasOn) {
    return;
  }
  if (enabled) {
    if (PASSIVE_BUZZER) {
      tone(BUZZER_PIN, BUZZER_FREQUENCY);
    } else {
      digitalWrite(BUZZER_PIN, HIGH);
    }
  } else {
    noTone(BUZZER_PIN);
    digitalWrite(BUZZER_PIN, LOW);
  }
  buzzerWasOn = enabled;
}
 
float readUltrasonic() {
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);
 
  long duration = pulseIn(ECHO_PIN, HIGH, 30000UL);
  if (duration == 0) {
    return -1.0;
  }
  return duration * 0.0343f / 2.0f;
}
 
void updateZoneLEDs(const String& zone, unsigned long now) {
  // Zone LEDs give visual proximity context; buzzer NEVER fires without laptop ALERT
  if (zone == "no_echo") {
    digitalWrite(LED_SAFE, LOW);
    digitalWrite(LED_CRITICAL, LOW);
    if (now - lastZoneBlinkTime >= BLINK_INTERVAL_MS) {
      lastZoneBlinkTime = now;
      zoneBlinkState = !zoneBlinkState;
      digitalWrite(LED_WARNING, zoneBlinkState ? HIGH : LOW);
    }
    return;
  }
  digitalWrite(LED_SAFE, zone == "safe" ? HIGH : LOW);
  digitalWrite(LED_WARNING, (zone == "near" || zone == "warning") ? HIGH : LOW);
  digitalWrite(LED_CRITICAL, zone == "critical" ? HIGH : LOW);
}
 
void sendReport(float distCm, const String& zone) {
  bool pirOut = pirActive || pirReportLatch;
  bool gpsValid = gps.location.isValid() && gps.location.age() < 10000UL;
  Serial.print("{\"pir\":");
  Serial.print(pirOut ? 1 : 0);
  Serial.print(",\"event_id\":");
  Serial.print(eventId);
  Serial.print(",\"scan\":");
  Serial.print(scanActive ? 1 : 0);
  Serial.print(",\"dist_cm\":");
  Serial.print(distCm, 1);
  Serial.print(",\"zone\":\"");
  Serial.print(zone);
  Serial.print("\",\"gps_valid\":");
  Serial.print(gpsValid ? 1 : 0);
  Serial.print(",\"lat\":");
  Serial.print(gpsValid ? gps.location.lat() : 0.0, 6);
  Serial.print(",\"lon\":");
  Serial.print(gpsValid ? gps.location.lng() : 0.0, 6);
  Serial.print(",\"gps_sats\":");
  Serial.print(gps.satellites.isValid() ? gps.satellites.value() : 0);
  Serial.print(",\"gps_hdop\":");
  Serial.print(gps.hdop.isValid() ? gps.hdop.hdop() : 99.9, 1);
  Serial.print(",\"gps_chars\":");
  Serial.print(gps.charsProcessed());
  Serial.print(",\"gps_age_ms\":");
  Serial.print(gps.location.isValid() ? (long)gps.location.age() : -1L);
  Serial.print(",\"warmup\":");
  Serial.print(warmupDone ? 1 : 0);
  Serial.println("}");
}
