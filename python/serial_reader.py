"""
GajaAlert - Serial Reader Module
Reads Arduino sensor data over USB serial and sends commands back.
 
Supports BOTH serial protocols automatically:
  1. Structured JSON (from arduino/GajaAlert_PIR.ino):
     {"pir":0/1,"event_id":<int>,"scan":0/1,"dist_cm":<float>,"zone":"...","gps_valid":0/1,"lat":<float>,"lon":<float>,"warmup":0/1}
  2. Human-readable telemetry lines (from sketch_aug14g.ino):
     Distance: 45 cm | Status: CRITICAL | PIR: MOTION DETECTED | GPS: Waiting for fix
"""
 
import json
import math
import re
import threading
import time
from collections import deque
 
import serial
import serial.tools.list_ports
 
 
def list_serial_ports():
    """Return available serial COM ports on the system."""
    ports = []
    for p in serial.tools.list_ports.comports():
        ports.append({
            "device": p.device,
            "description": p.description,
            "hwid": p.hwid
        })
    return ports
 
 
def _format_serial_error(port, exc, during_read=False):
    """Produce a clear, actionable message for common Windows COM port errors."""
    msg = str(exc)
    lower = msg.lower()
    if during_read or "clearcommerror" in lower or "readfile" in lower or "writefile" in lower:
        return f"{port} disconnected (check USB cable / replug Arduino)."
    if "access is denied" in lower or "permissionerror" in lower:
        return (
            f"{port} is busy (Access denied). Close Arduino IDE Serial Monitor "
            "or any other app holding the port."
        )
    if "cannot find the file" in lower or "filenotfounderror" in lower:
        return f"{port} not found. Check USB cable connection and COM port."
    return msg
 
 
class SensorData:
    """Holds the latest parsed sensor readings from Arduino."""
 
    def __init__(self):
        self.pir_active = False
        self.event_id = 0
        self.scan_active = False
        self.distance_cm = -1.0
        self.zone = "no_echo"
        self.gps_valid = False
        self.latitude = 0.0
        self.longitude = 0.0
        self.gps_sats = 0
        self.gps_hdop = 99.9
        self.gps_chars = 0
        self.gps_age_ms = -1
        self.raw_line = ""
        self.timestamp = None
        self.received_epoch = 0.0
        self.protocol = None  # "json" | "text"
 
    def to_dict(self):
        return {
            "pir_active": self.pir_active,
            "event_id": self.event_id,
            "scan_active": self.scan_active,
            "distance_cm": self.distance_cm,
            "zone": self.zone,
            "gps_valid": self.gps_valid,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "gps_sats": self.gps_sats,
            "gps_hdop": self.gps_hdop,
            "gps_chars": self.gps_chars,
            "gps_age_ms": self.gps_age_ms,
            "timestamp": self.timestamp,
            "received_epoch": self.received_epoch,
            "raw_line": self.raw_line,
            "protocol": self.protocol,
        }
 
    def __str__(self):
        pir = "MOTION" if self.pir_active else "idle"
        gps = f"({self.latitude:.6f}, {self.longitude:.6f})" if self.gps_valid else "no fix"
        return f"[PIR:{pir} Event:{self.event_id} Dist:{self.distance_cm}cm Zone:{self.zone} GPS:{gps}]"
 
 
class SerialReader:
    """Reads and parses Arduino serial messages in a background thread."""
 
    _TEXT_DIST_RE = re.compile(r"Distance:\s*(NO\s+ECHO|-?\d+(?:\.\d+)?)\s*(?:cm)?", re.IGNORECASE)
    _TEXT_STATUS_RE = re.compile(r"Status:\s*([A-Za-z0-9_ ]+?)(?:\s*\||$)", re.IGNORECASE)
    _TEXT_PIR_RE = re.compile(r"PIR:\s*(MOTION\s+DETECTED|NO\s+MOTION|HIGH|LOW|1|0)", re.IGNORECASE)
    _TEXT_GPS_RE = re.compile(r"GPS:\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)", re.IGNORECASE)
 
    _BANNER_PREFIXES = (
        "====",
        "GAJAALERT STARTING",
        "Arduino UNO",
        "Ultrasonic sensor",
        "PIR sensor",
        "GPS ",
        "System ready",
        "ALERT STATE CHANGED",
    )
 
    def __init__(self, port="COM3", baud_rate=9600):
        self.port = port
        self.baud_rate = baud_rate
        self.serial_conn = None
        self.is_running = False
        self.is_connected = False
        self.latest_data = SensorData()
        self._thread = None
        self._lock = threading.Lock()
        self._last_event_id = -1
        self._prev_text_pir = False
        self._text_event_counter = 0
        self.on_new_event = None  # Callback: called when a new PIR event is detected
 
        # Telemetry & diagnostics
        self.rx_count = 0
        self.parse_errors = 0
        self.last_message_time = 0.0
        self.warmup_done = None  # None = unknown, False = warming up, True = complete
        self.last_ack = None
        self.last_ack_time = 0.0
        self.last_error = None
        self.serial_logs = deque(maxlen=40)
 
    def _log(self, source, message):
        entry = {
            "time": time.strftime("%H:%M:%S"),
            "source": source,
            "message": message,
        }
        with self._lock:
            self.serial_logs.append(entry)
 
    def start(self):
        """Open serial port and start reading in background."""
        self.stop()
        try:
            self.serial_conn = serial.Serial(
                port=self.port,
                baudrate=self.baud_rate,
                timeout=1
            )
            time.sleep(2)  # Wait for Arduino reset after serial open
            self.is_running = True
            self.is_connected = True
            self.last_error = None
            self.warmup_done = None
            self._last_event_id = -1
            self._prev_text_pir = False
            self._thread = threading.Thread(target=self._read_loop, daemon=True)
            self._thread.start()
            self._log("SYS", f"Connected to {self.port} @ {self.baud_rate} baud")
            print(f"[SERIAL] Connected to {self.port} at {self.baud_rate} baud")
            return True
        except serial.SerialException as e:
            self.is_connected = False
            self.last_error = _format_serial_error(self.port, e)
            self._log("ERR", f"Cannot open {self.port}: {self.last_error}")
            print(f"[SERIAL] ERROR: {self.last_error}")
            return False
 
    def _read_loop(self):
        """Background thread: continuously read and parse serial lines."""
        while self.is_running:
            try:
                if self.serial_conn and self.serial_conn.in_waiting:
                    line = self.serial_conn.readline().decode('utf-8', errors='replace').strip()
                    if line:
                        self._parse_line(line)
                else:
                    time.sleep(0.03)
            except Exception as e:
                if self.is_running:
                    self.is_running = False
                    self.is_connected = False
                    self.last_error = _format_serial_error(self.port, e, during_read=True)
                    self._log("ERR", f"Serial read error: {self.last_error}")
                    print(f"[SERIAL] Read error: {self.last_error}")
                try:
                    if self.serial_conn and self.serial_conn.is_open:
                        self.serial_conn.close()
                except Exception:
                    pass
                self.serial_conn = None
                break
 
    def _parse_text_telemetry(self, line):
        """Parse human-readable lines from sketch_aug14g.ino.
 
        Returns True if recognized as a telemetry status line, False otherwise.
        """
        pir_match = self._TEXT_PIR_RE.search(line)
        dist_match = self._TEXT_DIST_RE.search(line)
        if not pir_match and not dist_match:
            return False
 
        now = time.time()
        pir_active = False
        if pir_match:
            token = pir_match.group(1).upper()
            pir_active = token in ("MOTION DETECTED", "HIGH", "1")
 
        dist_cm = -1.0
        if dist_match:
            d_raw = dist_match.group(1).upper()
            if "NO" not in d_raw:
                try:
                    dist_cm = float(d_raw)
                except ValueError:
                    dist_cm = -1.0
 
        zone = "no_echo"
        status_match = self._TEXT_STATUS_RE.search(line)
        if status_match:
            st = status_match.group(1).strip().upper()
            zone_map = {
                "SAFE": "safe",
                "NEAR": "near",
                "WARNING": "warning",
                "CRITICAL": "critical",
                "SENSOR ERROR": "no_echo",
                "STARTING": "no_echo",
            }
            zone = zone_map.get(st, "no_echo")
        elif dist_cm > 0:
            if dist_cm <= 25.0:
                zone = "critical"
            elif dist_cm <= 50.0:
                zone = "warning"
            elif dist_cm <= 100.0:
                zone = "near"
            else:
                zone = "safe"
 
        gps_valid = False
        lat = 0.0
        lon = 0.0
        gps_match = self._TEXT_GPS_RE.search(line)
        if gps_match:
            gps_valid = True
            lat = float(gps_match.group(1))
            lon = float(gps_match.group(2))
 
        new_event_id = None
        with self._lock:
            self.rx_count += 1
            self.last_message_time = now
            self.warmup_done = True
 
            if pir_active and not self._prev_text_pir:
                self._text_event_counter += 1
                new_event_id = self._text_event_counter
            self._prev_text_pir = pir_active
 
            self.latest_data.pir_active = pir_active
            self.latest_data.event_id = self._text_event_counter
            self.latest_data.scan_active = pir_active
            self.latest_data.distance_cm = dist_cm
            self.latest_data.zone = zone
            self.latest_data.gps_valid = gps_valid
            self.latest_data.latitude = lat
            self.latest_data.longitude = lon
            self.latest_data.raw_line = line
            self.latest_data.timestamp = time.strftime("%Y-%m-%dT%H:%M:%S")
            self.latest_data.received_epoch = now
            self.latest_data.protocol = "text"
 
        if new_event_id is not None:
            self._log("PIR", f"Motion event #{new_event_id} (text protocol) triggered")
            if self.on_new_event:
                self.on_new_event(new_event_id)
 
        return True
 
    def _parse_line(self, line):
        """Parse a JSON sensor message, text telemetry line, or status comment from Arduino."""
        if line.startswith("//"):
            msg = line[2:].strip()
            self._log("UNO", msg)
            lower = msg.lower()
            with self._lock:
                self.last_message_time = time.time()
                if "warm-up in progress" in lower or "warmup in progress" in lower:
                    self.warmup_done = False
                elif "warm-up complete" in lower or "monitoring active" in lower:
                    self.warmup_done = True
                if "acknowledged" in lower:
                    self.last_ack = msg
                    self.last_ack_time = time.time()
            return
 
        new_event_id = None
        try:
            data = json.loads(line)
            if not isinstance(data, dict):
                raise ValueError("JSON root must be an object")
 
            # Validate the complete packet before publishing any sensor values.
            for field in ("pir", "scan", "gps_valid"):
                if data.get(field, 0) not in (0, 1, False, True):
                    raise ValueError(f"Invalid {field}")
            packet = SensorData()
            packet.pir_active = bool(data.get("pir", 0))
            packet.event_id = int(data.get("event_id", 0))
            packet.scan_active = bool(data.get("scan", 0))
            packet.distance_cm = float(data.get("dist_cm", -1.0))
            packet.zone = str(data.get("zone", "no_echo"))
            packet.gps_valid = bool(data.get("gps_valid", 0))
            packet.latitude = float(data.get("lat", 0.0))
            packet.longitude = float(data.get("lon", 0.0))
            packet.gps_sats = int(data.get("gps_sats", 0))
            packet.gps_hdop = float(data.get("gps_hdop", 99.9))
            packet.gps_chars = int(data.get("gps_chars", 0))
            packet.gps_age_ms = int(data.get("gps_age_ms", -1))
            if not all(math.isfinite(value) for value in (
                    packet.distance_cm, packet.latitude, packet.longitude, packet.gps_hdop)):
                raise ValueError("Non-finite telemetry")
            if not (-90 <= packet.latitude <= 90 and -180 <= packet.longitude <= 180):
                raise ValueError("Invalid GPS coordinates")
            if packet.distance_cm < -1 or packet.event_id < 0:
                raise ValueError("Invalid sensor value")
            if "warmup" in data and data["warmup"] not in (0, 1, False, True):
                raise ValueError("Invalid warmup state")
            now = time.time()
            packet.raw_line = line
            packet.timestamp = time.strftime("%Y-%m-%dT%H:%M:%S")
            packet.received_epoch = now
            packet.protocol = "json"
            with self._lock:
                self.rx_count += 1
                self.last_message_time = now
                if "warmup" in data:
                    self.warmup_done = bool(data["warmup"])
                elif self.warmup_done is None:
                    self.warmup_done = True
                previous = self.latest_data
                if packet.pir_active and (not previous.pir_active or packet.event_id != self._last_event_id):
                    self._last_event_id = packet.event_id
                    new_event_id = packet.event_id
                self.latest_data = packet
 
            if new_event_id is not None:
                self._log("PIR", f"Motion event #{new_event_id} triggered")
                if self.on_new_event:
                    self.on_new_event(new_event_id)
 
        except (json.JSONDecodeError, ValueError, TypeError):
            if self._parse_text_telemetry(line):
                return
            stripped = line.strip()
            if any(stripped.startswith(p) for p in self._BANNER_PREFIXES):
                self._log("UNO", stripped)
                with self._lock:
                    self.last_message_time = time.time()
                return
            with self._lock:
                self.parse_errors += 1
            if line:
                self._log("RAW", line)
                print(f"[SERIAL] Unparsed: {line}")
 
    def get_latest(self):
        """Get a copy of the latest sensor data (thread-safe)."""
        with self._lock:
            data = SensorData()
            data.pir_active = self.latest_data.pir_active
            data.event_id = self.latest_data.event_id
            data.scan_active = self.latest_data.scan_active
            data.distance_cm = self.latest_data.distance_cm
            data.zone = self.latest_data.zone
            data.gps_valid = self.latest_data.gps_valid
            data.latitude = self.latest_data.latitude
            data.longitude = self.latest_data.longitude
            data.gps_sats = self.latest_data.gps_sats
            data.gps_hdop = self.latest_data.gps_hdop
            data.gps_chars = self.latest_data.gps_chars
            data.gps_age_ms = self.latest_data.gps_age_ms
            data.raw_line = self.latest_data.raw_line
            data.timestamp = self.latest_data.timestamp
            data.received_epoch = self.latest_data.received_epoch
            data.protocol = self.latest_data.protocol
            return data
 
    def get_diagnostics(self):
        """Return serial link health and recent log lines."""
        with self._lock:
            age_ms = None
            if self.last_message_time > 0:
                age_ms = int((time.time() - self.last_message_time) * 1000)
            return {
                "connected": self.is_connected,
                "port": self.port,
                "baud_rate": self.baud_rate,
                "protocol": self.latest_data.protocol,
                "rx_count": self.rx_count,
                "parse_errors": self.parse_errors,
                "last_msg_age_ms": age_ms,
                "warmup_done": self.warmup_done,
                "last_ack": self.last_ack,
                "last_error": self.last_error,
                "logs": list(self.serial_logs),
            }
 
    def send_command(self, command):
        """Send a command string to Arduino (e.g., 'ALERT' or 'SILENCE')."""
        if self.serial_conn and self.serial_conn.is_open:
            try:
                self.serial_conn.write(f"{command}\n".encode('utf-8'))
                self._log("TX", f"Sent command: {command}")
                print(f"[SERIAL] Sent: {command}")
                return True
            except Exception as e:
                self._log("ERR", f"Send error: {e}")
                print(f"[SERIAL] Send error: {e}")
        return False
 
    def stop(self):
        """Stop reading and close the serial port."""
        self.is_running = False
        self.is_connected = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2)
        if self.serial_conn and self.serial_conn.is_open:
            self.serial_conn.close()
        self.serial_conn = None
        print("[SERIAL] Disconnected")
 
    def __del__(self):
        self.stop()
 
 
if __name__ == "__main__":
    reader = SerialReader(port="COM3", baud_rate=9600)
 
    def on_event(event_id):
        print(f"\n*** NEW PIR EVENT #{event_id} ***\n")
 
    reader.on_new_event = on_event
 
    if reader.start():
        print("Reading serial data. Press Ctrl+C to stop.\n")
        try:
            while True:
                data = reader.get_latest()
                print(f"\r{data}", end="", flush=True)
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        reader.stop()
