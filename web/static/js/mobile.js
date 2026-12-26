/**
 * SERBot BuildSentinel - Mobile Robotic Cockpit Controller
 * Smartphone Camera Perception, 4WD Car Controls, Native Speech Alerts, and IMU Fusion
 */

document.addEventListener("DOMContentLoaded", () => {
  // UI Elements
  const video = document.getElementById("phone-camera");
  const processedView = document.getElementById("processed-view");
  const overlayCanvas = document.getElementById("overlay-canvas");
  const captureCanvas = document.getElementById("capture-canvas");
  const alertStrobe = document.getElementById("alert-strobe");
  const floatingAlert = document.getElementById("floating-alert-banner");
  const alertTypeBadge = document.getElementById("alert-banner-type");
  const alertMsgText = document.getElementById("alert-banner-msg");
  const btnDismissAlert = document.getElementById("btn-dismiss-alert");
  const fileInput = document.getElementById("mobile-cam-input");

  // Status & Telemetry
  const connDot = document.getElementById("conn-dot");
  const connTitle = document.getElementById("conn-title");
  const directivePill = document.getElementById("directive-pill");
  const directiveText = document.getElementById("directive-text");
  const scoreVal = document.getElementById("score-val");
  const mobileLatency = document.getElementById("mobile-latency");
  const mobileFps = document.getElementById("mobile-fps");
  const mobileImu = document.getElementById("mobile-imu");
  const horizonLine = document.getElementById("horizon-line");
  const camStatusLabel = document.getElementById("cam-status-label");

  // Camera Overlay Elements
  const camOverlay = document.getElementById("cam-permission-overlay");
  const btnRequestCam = document.getElementById("btn-request-cam");
  const httpsWarningBox = document.getElementById("https-warning-box");
  const btnSwitchHttps = document.getElementById("btn-switch-https");
  const btnShowChromeFlag = document.getElementById("btn-show-chrome-flag");
  const btnDirectSnap = document.getElementById("btn-direct-snap");
  const btnRunDemo = document.getElementById("btn-run-demo");

  // Security Context Check
  const isSecure = window.isSecureContext || location.hostname === "localhost" || location.hostname === "127.0.0.1";
  if (!isSecure && location.protocol === "http:") {
    const httpsUrl = `https://${location.hostname}:5001/mobile`;
    if (btnSwitchHttps) btnSwitchHttps.href = httpsUrl;
    if (httpsWarningBox) httpsWarningBox.style.display = "block";
  }

  // Drawer Metrics
  const dWorkersCnt = document.getElementById("d-workers-cnt");
  const dPpeCnt = document.getElementById("d-ppe-cnt");
  const dRangeVal = document.getElementById("d-range-val");
  const dTiltVal = document.getElementById("d-tilt-val");
  const interlockBanner = document.getElementById("interlock-banner");

  // Controls & Toggles
  const btnVoice = document.getElementById("btn-toggle-voice");
  const btnHaptic = document.getElementById("btn-toggle-haptic");
  const btnTorch = document.getElementById("btn-toggle-torch");
  const btnSwitchCam = document.getElementById("btn-switch-cam");
  const btnControls = document.getElementById("btn-toggle-controls");
  const robotDock = document.getElementById("robot-dock");
  const btnFwd = document.getElementById("btn-fwd");

  // Audio Context for Sonar Pings & Sirens
  let audioCtx = null;
  function initAudio() {
    if (!audioCtx) {
      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    }
  }

  // State
  let stream = null;
  let currentCameraFacing = "environment"; // default to rear phone camera
  let torchActive = false;
  let voiceAlertsEnabled = true;
  let hapticEnabled = true;
  let robotSpeed = 60;
  let currentSampleId = null;
  let isProcessingFrame = false;
  let lastSpokenTime = 0;
  let lastSpokenText = "";
  let collisionInterlockActive = false;
  let activeDriveAction = "STOP";

  // Phone IMU Sensor Readings
  const phoneSensors = {
    vibration_g: 0.08,
    pitch_deg: 0,
    roll_deg: 0,
    battery_pct: 95
  };

  // 1. Phone Sensor Telemetry Listeners (IMU)
  if (window.DeviceMotionEvent) {
    window.addEventListener("devicemotion", (e) => {
      const acc = e.accelerationIncludingGravity || e.acceleration;
      if (acc && acc.x !== null) {
        const mag = Math.sqrt((acc.x || 0)**2 + (acc.y || 0)**2 + (acc.z || 0)**2) / 9.81;
        phoneSensors.vibration_g = parseFloat(mag.toFixed(2));
        mobileImu.textContent = `${phoneSensors.vibration_g}g`;
      }
    });
  }

  if (window.DeviceOrientationEvent) {
    window.addEventListener("deviceorientation", (e) => {
      if (e.beta !== null && e.gamma !== null) {
        phoneSensors.pitch_deg = Math.round(e.beta);
        phoneSensors.roll_deg = Math.round(e.gamma);
        dTiltVal.textContent = `${phoneSensors.pitch_deg}°`;
        if (horizonLine) {
          horizonLine.style.transform = `rotate(${-phoneSensors.roll_deg}deg) translateY(${phoneSensors.pitch_deg * 0.5}px)`;
        }
      }
    });
  }

  // Read Battery API if available
  if (navigator.getBattery) {
    navigator.getBattery().then(bat => {
      phoneSensors.battery_pct = Math.round(bat.level * 100);
      bat.addEventListener("levelchange", () => {
        phoneSensors.battery_pct = Math.round(bat.level * 100);
      });
    }).catch(() => {});
  }

  // 2. Camera Stream Initialization with Multi-Tier Fallback
  async function getCameraStream() {
    const attempts = [
      {
        video: {
          facingMode: { ideal: currentCameraFacing },
          width: { ideal: 640 },
          height: { ideal: 480 }
        },
        audio: false
      },
      {
        video: { facingMode: currentCameraFacing },
        audio: false
      },
      {
        video: true,
        audio: false
      }
    ];

    for (const c of attempts) {
      try {
        const s = await navigator.mediaDevices.getUserMedia(c);
        if (s) return s;
      } catch (e) {
        console.warn("Camera attempt with constraints failed:", c, e);
      }
    }
    throw new Error("Unable to obtain camera stream with any constraints.");
  }

  async function startPhoneCamera() {
    initAudio();
    camStatusLabel.textContent = "● INITIALIZING REAR CAM...";

    // Stop existing stream if any
    if (stream) {
      stream.getTracks().forEach(t => t.stop());
      stream = null;
    }

    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error("getUserMedia unavailable: Insecure context (HTTP). Switch to HTTPS.");
      }

      stream = await getCameraStream();
      video.srcObject = stream;
      video.setAttribute("playsinline", "true");
      video.setAttribute("autoplay", "true");
      video.setAttribute("muted", "true");

      // Mobile browsers require explicit play()
      try {
        await video.play();
      } catch (playErr) {
        console.warn("Video play interrupted:", playErr);
      }

      video.style.display = "block";
      processedView.style.display = "none";
      currentSampleId = null;

      // Hide activation overlay on success
      if (camOverlay) camOverlay.style.display = "none";

      camStatusLabel.textContent = "● LIVE SMARTPHONE CAM";
      camStatusLabel.style.color = "var(--accent-green)";
    } catch (err) {
      console.warn("Camera streaming unavailable:", err);
      if (camOverlay) camOverlay.style.display = "flex";
      camStatusLabel.textContent = "● CAMERA STANDBY / DEMO";
      camStatusLabel.style.color = "var(--accent-amber)";
      if (!isSecure && httpsWarningBox) {
        httpsWarningBox.style.display = "block";
      }
    }
  }

  // Camera Overlay Button Listeners
  if (btnRequestCam) {
    btnRequestCam.addEventListener("click", () => {
      startPhoneCamera();
    });
  }

  if (btnDirectSnap) {
    btnDirectSnap.addEventListener("click", () => {
      if (camOverlay) camOverlay.style.display = "none";
      fileInput.click();
    });
  }

  if (btnRunDemo) {
    btnRunDemo.addEventListener("click", () => {
      if (camOverlay) camOverlay.style.display = "none";
      currentSampleId = "construction_workers.jpg";
      camStatusLabel.textContent = "● DEMO SCENARIO: WORKERS PPE";
      camStatusLabel.style.color = "var(--accent-cyan)";
      processCameraFrame();
    });
  }

  if (btnShowChromeFlag) {
    btnShowChromeFlag.addEventListener("click", () => {
      alert(
        "Android Chrome 1-Minute Fix:\n\n" +
        "1. Open a new tab in Chrome on your phone.\n" +
        "2. Paste this in the address bar:\n" +
        "   chrome://flags/#unsafely-treat-insecure-origin-as-secure\n" +
        "3. Set to 'Enabled' and enter: http://" + location.host + "\n" +
        "4. Tap 'Relaunch' at the bottom.\n\n" +
        "Now Chrome will treat this local URL as secure and allow camera access!"
      );
    });
  }

  // Switch Front/Rear Camera
  btnSwitchCam.addEventListener("click", () => {
    currentCameraFacing = (currentCameraFacing === "environment") ? "user" : "environment";
    startPhoneCamera();
  });

  // Toggle Torch/Flashlight
  btnTorch.addEventListener("click", async () => {
    if (!stream) return;
    const track = stream.getVideoTracks()[0];
    if (track && track.getCapabilities && track.getCapabilities().torch) {
      torchActive = !torchActive;
      try {
        await track.applyConstraints({ advanced: [{ torch: torchActive }] });
        btnTorch.classList.toggle("active", torchActive);
      } catch (e) {
        console.warn("Torch failed:", e);
      }
    } else {
      alert("Flashlight / Torch not supported on this device/camera.");
    }
  });

  // Toggle Voice Alerts
  btnVoice.addEventListener("click", () => {
    voiceAlertsEnabled = !voiceAlertsEnabled;
    btnVoice.classList.toggle("active", voiceAlertsEnabled);
    if (voiceAlertsEnabled) {
      speakAlert("Voice alerts enabled");
    }
  });

  // Toggle Haptic
  btnHaptic.addEventListener("click", () => {
    hapticEnabled = !hapticEnabled;
    btnHaptic.classList.toggle("active", hapticEnabled);
    if (hapticEnabled && navigator.vibrate) {
      navigator.vibrate(100);
    }
  });

  // Toggle Controls Dock
  btnControls.addEventListener("click", () => {
    robotDock.classList.toggle("collapsed");
    btnControls.classList.toggle("active", !robotDock.classList.contains("collapsed"));
  });

  // 3. Audio & Voice Alerts Engine (Phone Native Capabilities)
  function speakAlert(text) {
    if (!voiceAlertsEnabled || !('speechSynthesis' in window)) return;
    const now = Date.now();
    // Prevent repeating the same speech alert within 4.5 seconds
    if (text === lastSpokenText && (now - lastSpokenTime) < 4500) return;

    lastSpokenTime = now;
    lastSpokenText = text;

    try {
      window.speechSynthesis.cancel();
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.rate = 1.05;
      utterance.pitch = 1.0;
      utterance.volume = 1.0;
      window.speechSynthesis.speak(utterance);
    } catch (e) {
      console.warn("Speech synthesis error:", e);
    }
  }

  function playAlertTone(type = "warning") {
    if (!audioCtx) return;
    try {
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.connect(gain);
      gain.connect(audioCtx.destination);

      if (type === "critical") {
        // Two-tone high-urgency siren
        osc.type = "sawtooth";
        osc.frequency.setValueAtTime(880, audioCtx.currentTime);
        osc.frequency.exponentialRampToValueAtTime(440, audioCtx.currentTime + 0.25);
        gain.gain.setValueAtTime(0.3, audioCtx.currentTime);
        gain.gain.linearRampToValueAtTime(0.01, audioCtx.currentTime + 0.3);
        osc.start();
        osc.stop(audioCtx.currentTime + 0.3);
      } else {
        // Single sonar proximity chirp
        osc.type = "sine";
        osc.frequency.setValueAtTime(650, audioCtx.currentTime);
        gain.gain.setValueAtTime(0.2, audioCtx.currentTime);
        gain.gain.linearRampToValueAtTime(0.01, audioCtx.currentTime + 0.15);
        osc.start();
        osc.stop(audioCtx.currentTime + 0.15);
      }
    } catch (e) {
      // Audio autoplay policy
    }
  }

  function triggerPhoneHaptic(isCritical) {
    if (!hapticEnabled || !navigator.vibrate) return;
    if (isCritical) {
      navigator.vibrate([250, 100, 250, 100, 400]);
    } else {
      navigator.vibrate([150, 80, 150]);
    }
  }

  // 4. Floating Alert Display
  function showFloatingAlert(badgeText, message, isCritical) {
    alertTypeBadge.textContent = badgeText;
    alertMsgText.textContent = message;
    floatingAlert.style.display = "flex";

    if (isCritical) {
      alertStrobe.classList.add("active-strobe");
      floatingAlert.style.background = "rgba(255, 51, 75, 0.95)";
      playAlertTone("critical");
      triggerPhoneHaptic(true);
    } else {
      alertStrobe.classList.remove("active-strobe");
      floatingAlert.style.background = "rgba(255, 170, 0, 0.95)";
      playAlertTone("warning");
      triggerPhoneHaptic(false);
    }
  }

  btnDismissAlert.addEventListener("click", () => {
    floatingAlert.style.display = "none";
    alertStrobe.classList.remove("active-strobe");
    if (window.speechSynthesis) window.speechSynthesis.cancel();
  });

  // 5. Continuous AI Perception Loop
  async function processCameraFrame() {
    if (isProcessingFrame) return;

    let imageBase64 = null;

    // Check if live video is streaming
    if (!currentSampleId && video.readyState >= 2 && video.videoWidth > 0) {
      captureCanvas.width = 640;
      captureCanvas.height = Math.round(640 * (video.videoHeight / video.videoWidth));
      const ctx = captureCanvas.getContext("2d");
      ctx.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
      imageBase64 = captureCanvas.toDataURL("image/jpeg", 0.75);
    }

    // If neither video nor sample is active, skip
    if (!imageBase64 && !currentSampleId) return;

    isProcessingFrame = true;
    const reqStart = Date.now();

    const payload = {
      image_b64: imageBase64,
      sample_id: currentSampleId,
      telemetry: {
        vibration_g: phoneSensors.vibration_g,
        temperature_c: 29.5,
        tilt_pitch: phoneSensors.pitch_deg,
        tilt_roll: phoneSensors.roll_deg,
        battery_pct: phoneSensors.battery_pct
      }
    };

    try {
      const res = await fetch("/api/mobile/frame", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });

      if (res.ok) {
        const report = await res.json();
        const latency = Date.now() - reqStart;
        mobileLatency.textContent = `${latency} ms`;
        mobileFps.textContent = `${Math.round(1000 / Math.max(1, latency))}`;
        updateMobileUI(report);
      }
    } catch (err) {
      console.warn("Frame post error:", err);
      connDot.style.background = "var(--accent-red)";
      connTitle.textContent = "RECONNECTING";
    } finally {
      isProcessingFrame = false;
    }
  }

  // 6. Update Mobile HUD with AI Results
  function updateMobileUI(report) {
    connDot.style.background = "var(--accent-green)";
    connTitle.textContent = "SERBOT 4WD";

    // Show annotated frame if in sample mode or user preference
    if (report.annotated_image_b64) {
      processedView.src = report.annotated_image_b64;
      if (currentSampleId) {
        processedView.style.display = "block";
        video.style.display = "none";
      }
    }

    // Safety Score
    const score = report.site_safety_score ?? 100;
    scoreVal.textContent = score;
    if (score < 50) {
      scoreVal.style.color = "var(--accent-red)";
    } else if (score < 80) {
      scoreVal.style.color = "var(--accent-amber)";
    } else {
      scoreVal.style.color = "var(--accent-green)";
    }

    // Navigation Directive
    const nav = report.nav_command || "PROCEED_SAFE";
    directiveText.textContent = nav.replace("_", " ");
    directivePill.className = `nav-directive-pill ${nav.includes("STOP") ? "critical" : (nav.includes("STEER") ? "warning" : "safe")}`;

    // Collision Interlock Handling
    collisionInterlockActive = Boolean(report.collision_interlock);
    if (collisionInterlockActive) {
      interlockBanner.textContent = "COLLISION LOCKOUT: STOPPED";
      interlockBanner.className = "interlock-status danger";
      btnFwd.classList.add("disabled-interlock");
    } else {
      interlockBanner.textContent = "INTERLOCK: CLEAR";
      interlockBanner.className = "interlock-status";
      btnFwd.classList.remove("disabled-interlock");
    }

    // Drawer metrics
    const ppe = report.ppe || {};
    const workers = ppe.worker_reports || [];
    const ppeViolations = ppe.violations || [];
    dWorkersCnt.textContent = workers.length;
    dPpeCnt.textContent = ppeViolations.length;

    const closestM = report.obstacles?.closest_distance_m;
    dRangeVal.textContent = closestM ? `${closestM.toFixed(1)} m` : "-- m";

    // Spoken Alerts from Phone Speaker
    const spoken = report.spoken_alerts || [];
    if (spoken.length > 0) {
      const topAlert = spoken[0];
      const isCrit = topAlert.toLowerCase().includes("emergency") || topAlert.toLowerCase().includes("danger") || topAlert.toLowerCase().includes("stop");
      showFloatingAlert(isCrit ? "CRITICAL ALERT" : "SAFETY WARNING", topAlert, isCrit);
      speakAlert(topAlert);
    } else if (!collisionInterlockActive) {
      floatingAlert.style.display = "none";
      alertStrobe.classList.remove("active-strobe");
    }
  }

  // Run Perception Loop every 180ms
  setInterval(processCameraFrame, 180);

  // 7. 4WD Robot Car Controller Handlers
  async function sendRobotCommand(action) {
    initAudio();
    activeDriveAction = action;

    const payload = {
      action: action,
      speed: robotSpeed,
      interlock: collisionInterlockActive
    };

    try {
      await fetch("/api/robot/control", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
    } catch (e) {
      console.warn("Robot drive error:", e);
    }
  }

  // Attach touch and click to drive buttons
  document.querySelectorAll(".drive-btn").forEach(btn => {
    const dir = btn.dataset.dir;

    const handlePress = (e) => {
      e.preventDefault();
      if (btn.classList.contains("disabled-interlock") && dir === "FORWARD") {
        speakAlert("Collision lockout active. Cannot move forward.");
        return;
      }
      btn.classList.add("active-touch");
      if (hapticEnabled && navigator.vibrate) navigator.vibrate(40);
      sendRobotCommand(dir);
    };

    const handleRelease = (e) => {
      e.preventDefault();
      btn.classList.remove("active-touch");
      if (dir !== "STOP") {
        sendRobotCommand("STOP");
      }
    };

    btn.addEventListener("touchstart", handlePress, { passive: false });
    btn.addEventListener("touchend", handleRelease, { passive: false });
    btn.addEventListener("mousedown", handlePress);
    btn.addEventListener("mouseup", handleRelease);
  });

  // Speed Buttons
  document.querySelectorAll(".spd-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".spd-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      robotSpeed = parseInt(btn.dataset.spd);
      if (hapticEnabled && navigator.vibrate) navigator.vibrate(30);
    });
  });

  // 8. Scenario Test Buttons (Seminar Demo Features)
  const srcPills = document.querySelectorAll(".src-pill");
  function setActivePill(pill) {
    srcPills.forEach(p => p.classList.remove("active"));
    pill.classList.add("active");
  }

  document.getElementById("btn-src-live").addEventListener("click", (e) => {
    setActivePill(e.target);
    currentSampleId = null;
    startPhoneCamera();
  });

  document.getElementById("btn-src-snap").addEventListener("click", (e) => {
    setActivePill(e.target);
    fileInput.click();
  });

  fileInput.addEventListener("change", (e) => {
    const file = e.target.files[0];
    if (file) {
      const reader = new FileReader();
      reader.onload = (re) => {
        const b64 = re.target.result;
        currentSampleId = null;
        processedView.src = b64;
        processedView.style.display = "block";
        video.style.display = "none";
        camStatusLabel.textContent = "● USER SNAPSHOT INSPECTION";

        // Analyze snapshot immediately
        fetch("/api/mobile/frame", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image_b64: b64, telemetry: phoneSensors })
        }).then(r => r.json()).then(updateMobileUI).catch(console.error);
      };
      reader.readAsDataURL(file);
    }
  });

  // Pre-loaded Demo Test Buttons
  const scenarioMap = {
    "btn-src-workers": "construction_workers.jpg",
    "btn-src-hazard": "heavy_machinery.jpg",
    "btn-src-crack": "concrete_crack.jpg",
    "btn-src-fire": "fire_hazard.jpg"
  };

  Object.entries(scenarioMap).forEach(([btnId, sampleFile]) => {
    const btn = document.getElementById(btnId);
    if (btn) {
      btn.addEventListener("click", () => {
        setActivePill(btn);
        currentSampleId = sampleFile;
        camStatusLabel.textContent = `● TEST SCENARIO: ${sampleFile.replace('.jpg', '').toUpperCase()}`;
        camStatusLabel.style.color = "var(--accent-cyan)";
        processCameraFrame();
      });
    }
  });

  // Start phone camera on initial boot
  startPhoneCamera();
});

