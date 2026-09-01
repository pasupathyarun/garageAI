/**
 * AI Car Garage - Frontend Application Logic
 * Phase 3: Real-Time Camera Position Guidance (YOLO + Guidance Engine)
 */

document.addEventListener('DOMContentLoaded', () => {
    // Screen Elements
    const screenSelection = document.getElementById('region-selection-screen');
    const screenCamera = document.getElementById('camera-screen');
    const screenPreview = document.getElementById('preview-screen');

    // Region Select Buttons
    const regionCards = document.querySelectorAll('.region-card');

    // Camera Screen Elements
    const videoStream = document.getElementById('camera-stream');
    const canvasFallback = document.getElementById('camera-fallback');
    const fallbackNotification = document.getElementById('fallback-notification');
    const hudTargetRegionName = document.getElementById('hud-target-region');
    const hudStatusIndicator = document.getElementById('hud-status-indicator');
    const targetGuideBox = document.querySelector('.target-guide-box');
    const guidanceInstructionText = document.getElementById('guidance-instruction-text');
    const guidanceSubStatus = document.getElementById('guidance-sub-status');
    const metricDistance = document.getElementById('metric-distance');
    const metricRecAngle = document.getElementById('metric-rec-angle');
    const metricCurrentAngle = document.getElementById('metric-current-angle');

    // Bounding Box overlay
    const detectionBBox = document.getElementById('detection-bounding-box');
    const detectionBBoxLabel = document.getElementById('detection-bbox-label');

    // Guidance Arrows
    const arrowUp = document.getElementById('guidance-arrow-up');
    const arrowDown = document.getElementById('guidance-arrow-down');
    const arrowLeft = document.getElementById('guidance-arrow-left');
    const arrowRight = document.getElementById('guidance-arrow-right');
    const arrows = [arrowUp, arrowDown, arrowLeft, arrowRight];

    // Controls
    const btnBackToRegions = document.getElementById('btn-back-to-regions');
    const btnToggleAlignment = document.getElementById('btn-toggle-alignment');
    const btnCaptureImage = document.getElementById('btn-capture-image');
    const cameraFlash = document.getElementById('camera-flash');

    // YOLO Detection telemetry elements
    const hudDetectionStatus = document.getElementById('hud-detection-status');
    const hudDetectedCount = document.getElementById('hud-detected-count');
    const hudDetectionConfidence = document.getElementById('hud-detection-confidence');

    // Preview Screen Elements
    const capturedImageDisplay = document.getElementById('captured-image-display');
    const qualityProcessingOverlay = document.getElementById('quality-processing-overlay');
    const qualityResultBanner = document.getElementById('quality-result-banner');
    const qualityBannerIcon = document.getElementById('quality-banner-icon');
    const qualityBannerTitle = document.getElementById('quality-banner-title');
    const qualityBannerSubtitle = document.getElementById('quality-banner-subtitle');
    const qualityMetricsList = document.getElementById('quality-metrics-list');
    const qualitySummaryTitle = document.getElementById('quality-summary-title');
    const qualitySummaryDesc = document.getElementById('quality-summary-desc');
    const qualityVerdictBadge = document.getElementById('quality-verdict-badge');
    const qualityVerdictText = document.getElementById('quality-verdict-text');
    const qualityScoreNum = document.getElementById('quality-score-num');
    const qualityProblemsContainer = document.getElementById('quality-problems-container');
    const qualityProblemsList = document.getElementById('quality-problems-list');
    const qualityExplanationIcon = document.getElementById('quality-explanation-icon');
    const previewRegionName = document.getElementById('preview-region-name');
    const btnRetakeImage = document.getElementById('btn-retake-image');
    const btnContinueInspection = document.getElementById('btn-continue-inspection');

    // Phase 5 Session HUD Elements
    const sessionIdDisplay = document.getElementById('session-id-display');
    const vehicleIdDisplay = document.getElementById('vehicle-id-display');
    const sessionStatusDisplay = document.getElementById('session-status-display');
    const btnNewInspection = document.getElementById('btn-new-inspection');
    const trackerProgressCount = document.getElementById('tracker-progress-count');
    const trackerProgressBarFill = document.getElementById('tracker-progress-bar-fill');
    const trackerChecklist = document.getElementById('tracker-checklist');
    const btnCompleteInspectionUI = document.getElementById('btn-complete-inspection-ui');

    // Completion Modal Elements
    const completionModal = document.getElementById('completion-modal');
    const modalSessionInfo = document.getElementById('modal-session-info');
    const modalStatusBanner = document.getElementById('modal-status-banner');
    const modalStatusTitle = document.getElementById('modal-status-title');
    const modalStatusDesc = document.getElementById('modal-status-desc');
    const modalStatPhotos = document.getElementById('modal-stat-photos');
    const modalStatCompleted = document.getElementById('modal-stat-completed');
    const modalCompletedList = document.getElementById('modal-completed-list');
    const modalMissingSection = document.getElementById('modal-missing-section');
    const modalMissingList = document.getElementById('modal-missing-list');
    const btnModalClose = document.getElementById('btn-modal-close');
    const btnModalNewInspection = document.getElementById('btn-modal-new-inspection');

    // Mode Selector & Upload Elements (Phase 6B)
    const btnModeCamera = document.getElementById('btn-mode-camera');
    const btnModeUpload = document.getElementById('btn-mode-upload');
    const uploadModeContainer = document.getElementById('upload-mode-container');
    const uploadDropzone = document.getElementById('upload-dropzone');
    const imageFileInput = document.getElementById('image-file-input');
    const btnBrowseFile = document.getElementById('btn-browse-file');
    const uploadFilePreviewStrip = document.getElementById('upload-file-preview-strip');
    const uploadFilenameText = document.getElementById('upload-filename-text');
    const btnSubmitUploadedImage = document.getElementById('btn-submit-uploaded-image');

    // Main Home Screen Mode Buttons & Upload Section
    const mainBtnModeCamera = document.getElementById('main-btn-mode-camera');
    const mainBtnModeUpload = document.getElementById('main-btn-mode-upload');
    const mainUploadSection = document.getElementById('main-upload-section');
    const mainHomeDropzone = document.getElementById('main-home-dropzone');
    const mainHomeFileInput = document.getElementById('main-home-file-input');
    const mainHomeBrowseBtn = document.getElementById('main-home-browse-btn');
    const mainHomeFilePreviewStrip = document.getElementById('main-home-file-preview-strip');
    const mainHomeThumbPreview = document.getElementById('main-home-thumb-preview');
    const mainHomeFilenameText = document.getElementById('main-home-filename-text');
    const mainHomeSubmitBtn = document.getElementById('main-home-submit-btn');
    const mainUploadRegionLabel = document.getElementById('main-upload-region-label');
    const uploadThumbPreview = document.getElementById('upload-thumb-preview');

    // Damage Results Card Elements (Phase 6B)
    const damageDetectionCard = document.getElementById('damage-detection-card');
    const damageCountBadge = document.getElementById('damage-count-badge');
    const damageItemsContainer = document.getElementById('damage-items-container');

    // ── App State ──────────────────────────────────────────────────────────────
    let currentMode = 'camera'; // 'camera' | 'upload'
    let selectedUploadFile = null;
    let currentStream = null;
    let fallbackInterval = null;
    let detectionInterval = null;
    let isDetecting = false;
    let selectedRegion = 'Front';
    let captureReady = false;
    let orientationSupported = false;

    // Phase 5 Inspection Session State
    let currentSession = null;
    const CORE_REGIONS = ['front', 'bonnet', 'left_front_door', 'right_front_door'];

    // ── Smoothing History (5-frame moving average) ─────────────────────────────
    const SMOOTH_WINDOW = 5;
    let smoothHistory = [];   // array of { cx, cy, w, h }

    function resetSmoothing() { smoothHistory = []; }

    function addToHistory(cx, cy, w, h) {
        smoothHistory.push({ cx, cy, w, h });
        if (smoothHistory.length > SMOOTH_WINDOW) smoothHistory.shift();
    }

    function getSmoothed() {
        if (smoothHistory.length === 0) return null;
        const n = smoothHistory.length;
        const avg = smoothHistory.reduce(
            (acc, f) => ({
                cx: acc.cx + f.cx, cy: acc.cy + f.cy,
                w: acc.w + f.w, h: acc.h + f.h
            }),
            { cx: 0, cy: 0, w: 0, h: 0 }
        );
        return { cx: avg.cx / n, cy: avg.cy / n, w: avg.w / n, h: avg.h / n };
    }

    // ── Simulator Image Asset ──────────────────────────────────────────────────
    const simImage = new Image();
    simImage.src = '/frontend/car_sample.png';

    // ==========================================
    // SCREEN TRANSITION UTILITIES
    // ==========================================
    function showScreen(screen) {
        document.querySelectorAll('.screen').forEach(s => s.classList.remove('active'));
        screen.classList.add('active');
    }

    // ==========================================
    // CAMERA AND FALLBACK RENDERING
    // ==========================================
    async function startCamera() {
        captureReady = false;
        resetSmoothing();
        resetGuidanceHUD();

        if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
            try {
                const constraints = {
                    video: { facingMode: 'environment', width: { ideal: 1280 }, height: { ideal: 720 } },
                    audio: false
                };
                currentStream = await navigator.mediaDevices.getUserMedia(constraints);
                videoStream.srcObject = currentStream;
                videoStream.classList.remove('hidden');
                canvasFallback.classList.add('hidden');
                fallbackNotification.classList.add('hidden');
                if (fallbackInterval) { clearInterval(fallbackInterval); fallbackInterval = null; }
            } catch (err) {
                console.warn("Camera not available, starting simulator.", err);
                startCameraFallback();
            }
        } else {
            startCameraFallback();
        }

        // Start guidance polling loop
        if (detectionInterval) clearInterval(detectionInterval);
        detectionInterval = setInterval(sendFrameForGuidance, 250);
    }

    function stopCamera() {
        if (currentStream) { currentStream.getTracks().forEach(t => t.stop()); currentStream = null; }
        if (fallbackInterval) { clearInterval(fallbackInterval); fallbackInterval = null; }
        if (detectionInterval) { clearInterval(detectionInterval); detectionInterval = null; }
        if (detectionBBox) detectionBBox.classList.add('hidden');
    }


    /**
     * Fallback Simulator: Draws the car sample photo with subtle jitter.
     * YOLO + guidance engine run on these canvas frames to produce real results.
     */
    function startCameraFallback() {
        videoStream.classList.add('hidden');
        canvasFallback.classList.remove('hidden');
        fallbackNotification.classList.remove('hidden');

        const ctx = canvasFallback.getContext('2d');

        function resizeCanvas() {
            canvasFallback.width = canvasFallback.parentElement.clientWidth || 640;
            canvasFallback.height = canvasFallback.parentElement.clientHeight || 480;
        }
        resizeCanvas();
        window.addEventListener('resize', resizeCanvas);
        let frameCount = 0;
        if (fallbackInterval) clearInterval(fallbackInterval);

        fallbackInterval = setInterval(() => {
            frameCount++;
            const w = canvasFallback.width;
            const h = canvasFallback.height;

            ctx.fillStyle = '#151722';
            ctx.fillRect(0, 0, w, h);

            if (simImage.complete && simImage.naturalWidth !== 0) {
                ctx.save();
                const jitterX = captureReady
                    ? Math.sin(frameCount * 0.02) * 1.5
                    : Math.sin(frameCount * 0.05) * 8;
                const jitterY = captureReady
                    ? Math.cos(frameCount * 0.02) * 1.0
                    : Math.cos(frameCount * 0.04) * 6;

                const scale = Math.max(w / simImage.naturalWidth, h / simImage.naturalHeight);
                const imgW = simImage.naturalWidth * scale;
                const imgH = simImage.naturalHeight * scale;
                ctx.drawImage(simImage,
                    (w - imgW) / 2 + jitterX,
                    (h - imgH) / 2 + jitterY,
                    imgW, imgH);
                ctx.restore();
            } else {
                // Grid placeholder while image loads
                ctx.strokeStyle = '#25293d'; ctx.lineWidth = 1;
                for (let x = 0; x < w; x += 40) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke(); }
                for (let y = 0; y < h; y += 40) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke(); }
                ctx.fillStyle = '#9ca3af'; ctx.font = '14px Outfit'; ctx.textAlign = 'center';
                ctx.fillText('Loading simulator assets...', w / 2, h / 2);
            }
        }, 1000 / 30); // 30 FPS
    }

    // ==========================================
    // GUIDANCE HUD RESET
    // ==========================================
    function resetGuidanceHUD() {
        if (hudDetectionStatus) { hudDetectionStatus.textContent = 'SEARCHING...'; hudDetectionStatus.className = 'status-searching-orange'; }
        if (hudDetectedCount) hudDetectedCount.textContent = '0';
        if (hudDetectionConfidence) hudDetectionConfidence.textContent = '0%';
        if (detectionBBox) detectionBBox.classList.add('hidden');
        if (guidanceInstructionText) guidanceInstructionText.textContent = 'SEARCHING FOR VEHICLE...';
        if (guidanceInstructionText) guidanceInstructionText.classList.remove('correct');
        if (guidanceSubStatus) guidanceSubStatus.textContent = '';
        if (metricDistance) { metricDistance.textContent = '—'; metricDistance.className = 'metric-value'; }
        if (hudStatusIndicator) { hudStatusIndicator.textContent = 'SEARCHING'; hudStatusIndicator.className = 'status-searching-orange'; }
        targetGuideBox && targetGuideBox.classList.remove('correct');
        arrows.forEach(a => a.classList.remove('active'));
        captureReady = false;
        setCaptureButtonState(false);
    }

    // ==========================================
    // PHASE 3: GUIDANCE POLLING
    // ==========================================
    async function sendFrameForGuidance() {
        if (isDetecting) return;

        const tempCanvas = document.createElement('canvas');
        let width = 0, height = 0;

        if (!videoStream.classList.contains('hidden') && videoStream.videoWidth > 0) {
            width = videoStream.videoWidth;
            height = videoStream.videoHeight;
            tempCanvas.width = width; tempCanvas.height = height;
            tempCanvas.getContext('2d').drawImage(videoStream, 0, 0, width, height);
        } else if (!canvasFallback.classList.contains('hidden') && canvasFallback.width > 0) {
            width = canvasFallback.width;
            height = canvasFallback.height;
            tempCanvas.width = width; tempCanvas.height = height;
            tempCanvas.getContext('2d').drawImage(canvasFallback, 0, 0, width, height);
        } else {
            return;
        }

        isDetecting = true;

        tempCanvas.toBlob(async (blob) => {
            if (!blob) { isDetecting = false; return; }

            const formData = new FormData();
            formData.append('file', blob, 'frame.jpg');

            try {
                const encodedRegion = encodeURIComponent(selectedRegion);
                const response = await fetch(`/api/guide?region=${encodedRegion}`, {
                    method: 'POST',
                    body: formData
                });

                if (!response.ok) throw new Error(`API ${response.status}`);

                const data = await response.json();

                // Only update UI if still in camera view
                if (screenCamera.classList.contains('active')) {
                    handleGuidanceResult(data, width, height);
                }
            } catch (err) {
                console.error('Guidance API error:', err);
                if (hudDetectionStatus) {
                    hudDetectionStatus.textContent = 'ERROR';
                    hudDetectionStatus.className = 'status-searching-orange';
                }
            } finally {
                isDetecting = false;
            }
        }, 'image/jpeg', 0.6);
    }

    // ==========================================
    // GUIDANCE RESULT HANDLER
    // ==========================================
    function handleGuidanceResult(data, sourceW, sourceH) {
        // ── No vehicle ─────────────────────────────────────────────────────────
        if (!data.vehicle_detected) {
            resetSmoothing();
            if (hudDetectionStatus) { hudDetectionStatus.textContent = 'SEARCHING...'; hudDetectionStatus.className = 'status-searching-orange'; }
            if (hudDetectedCount) hudDetectedCount.textContent = '0';
            if (hudDetectionConfidence) hudDetectionConfidence.textContent = '0%';
            if (guidanceInstructionText) {
                guidanceInstructionText.textContent = 'SEARCHING FOR VEHICLE...';
                guidanceInstructionText.classList.remove('correct');
            }
            if (guidanceSubStatus) guidanceSubStatus.textContent = '';
            if (hudStatusIndicator) { hudStatusIndicator.textContent = 'SEARCHING'; hudStatusIndicator.className = 'status-searching-orange'; }
            if (metricDistance) { metricDistance.textContent = '—'; metricDistance.className = 'metric-value'; }
            targetGuideBox && targetGuideBox.classList.remove('correct');
            arrows.forEach(a => a.classList.remove('active'));
            if (detectionBBox) detectionBBox.classList.add('hidden');
            captureReady = false;
            setCaptureButtonState(false);
            return;
        }

        // ── Smooth vehicle center ───────────────────────────────────────────────
        const vc = data.vehicle_center;
        const vb = data.vehicle_bbox;
        addToHistory(vc.x, vc.y, vb.x2 - vb.x1, vb.y2 - vb.y1);
        // (Smoothed values are informational — guidance is already computed server-side.)

        // ── Update telemetry HUD ────────────────────────────────────────────────
        const confPct = Math.round((data.confidence || 0) * 100);
        if (hudDetectionStatus) { hudDetectionStatus.textContent = 'ACTIVE'; hudDetectionStatus.className = 'status-active-green'; }
        if (hudDetectedCount) hudDetectedCount.textContent = '1';
        if (hudDetectionConfidence) hudDetectionConfidence.textContent = `${confPct}%`;

        // ── Draw bounding box overlay ───────────────────────────────────────────
        drawBoundingBox(vb, data.vehicle_center, confPct, sourceW, sourceH, data.overall_state);

        // ── Guidance instruction ────────────────────────────────────────────────
        const instr = data.instruction || '';
        const overall = data.overall_state || 'SEARCHING';
        const isCorrect = (overall === 'POSITION_CORRECT');
        captureReady = data.capture_ready || false;

        if (guidanceInstructionText) {
            guidanceInstructionText.textContent = instr;
            guidanceInstructionText.classList.toggle('correct', isCorrect);
        }

        // Sub-status line: show individual axis results
        if (guidanceSubStatus) {
            if (!isCorrect) {
                const hLabel = { 'ALIGNED': '✓ H-ALIGNED', 'TOO_LEFT': '← H', 'TOO_RIGHT': '→ H' }[data.horizontal] || '';
                const vLabel = { 'ALIGNED': '✓ V-ALIGNED', 'TOO_HIGH': '↑ V', 'TOO_LOW': '↓ V' }[data.vertical] || '';
                const sLabel = { 'CORRECT': '✓ DIST OK', 'TOO_FAR': 'CLOSER', 'TOO_CLOSE': 'FARTHER' }[data.scale] || '';
                guidanceSubStatus.textContent = [hLabel, vLabel, sLabel].filter(Boolean).join('  |  ');
            } else {
                guidanceSubStatus.textContent = '✓ H-ALIGNED  |  ✓ V-ALIGNED  |  ✓ DIST OK';
            }
        }

        // ── Overall status badge ────────────────────────────────────────────────
        if (hudStatusIndicator) {
            if (isCorrect) {
                hudStatusIndicator.textContent = 'CAPTURE READY';
                hudStatusIndicator.className = 'status-correct';
            } else {
                hudStatusIndicator.textContent = 'POSITIONING';
                hudStatusIndicator.className = 'status-positioning';
            }
        }

        // ── Target guide box colour ─────────────────────────────────────────────
        targetGuideBox && targetGuideBox.classList.toggle('correct', isCorrect);

        // ── Distance badge ──────────────────────────────────────────────────────
        if (metricDistance) {
            const dl = data.distance_label || '—';
            metricDistance.textContent = dl;
            metricDistance.className = 'metric-value';
            if (dl === 'TOO FAR') metricDistance.classList.add('dist-far');
            if (dl === 'TOO CLOSE') metricDistance.classList.add('dist-close');
            if (dl === 'CORRECT') metricDistance.classList.add('dist-ok');
        }

        // ── Directional arrows (single active at a time) ────────────────────────
        arrows.forEach(a => a.classList.remove('active'));
        if (!isCorrect) {
            if (data.horizontal === 'TOO_LEFT') arrowRight && arrowRight.classList.add('active');
            if (data.horizontal === 'TOO_RIGHT') arrowLeft && arrowLeft.classList.add('active');
            if (data.vertical === 'TOO_HIGH') arrowDown && arrowDown.classList.add('active');
            if (data.vertical === 'TOO_LOW') arrowUp && arrowUp.classList.add('active');
        }

        // ── Capture button ──────────────────────────────────────────────────────
        setCaptureButtonState(captureReady);

        // ── Recommended angle from backend ──────────────────────────────────────
        if (metricRecAngle && data.recommended_angle !== undefined) {
            metricRecAngle.textContent = `${data.recommended_angle}°`;
        }
    }

    // ==========================================
    // BOUNDING BOX OVERLAY RENDERER
    // ==========================================
    function drawBoundingBox(bbox, center, confPct, sourceW, sourceH, overall_state) {
        if (!detectionBBox || !bbox) return;

        const parent = videoStream.parentElement;
        const displayW = parent.clientWidth;
        const displayH = parent.clientHeight;
        if (!displayW || !displayH || !sourceW || !sourceH) return;

        const aspectSrc = sourceW / sourceH;
        const aspectDisp = displayW / displayH;
        let scale, offsetX = 0, offsetY = 0;

        if (aspectDisp > aspectSrc) {
            scale = displayW / sourceW;
            offsetY = (displayH - sourceH * scale) / 2;
        } else {
            scale = displayH / sourceH;
            offsetX = (displayW - sourceW * scale) / 2;
        }

        const left = bbox.x1 * scale + offsetX;
        const top = bbox.y1 * scale + offsetY;
        const width = (bbox.x2 - bbox.x1) * scale;
        const height = (bbox.y2 - bbox.y1) * scale;

        detectionBBox.style.left = `${left}px`;
        detectionBBox.style.top = `${top}px`;
        detectionBBox.style.width = `${width}px`;
        detectionBBox.style.height = `${height}px`;

        if (detectionBBoxLabel) {
            detectionBBoxLabel.textContent = `CAR  ${confPct}%`;
        }

        const isCorrect = (overall_state === 'POSITION_CORRECT');
        detectionBBox.classList.remove('hidden', 'aligned', 'misaligned');
        detectionBBox.classList.add(isCorrect ? 'aligned' : 'misaligned');
    }

    // ==========================================
    // CAPTURE BUTTON STATE
    // ==========================================
    function setCaptureButtonState(enabled) {
        if (!btnCaptureImage) return;
        if (enabled) {
            btnCaptureImage.classList.remove('disabled');
            btnCaptureImage.disabled = false;
        } else {
            btnCaptureImage.classList.add('disabled');
            btnCaptureImage.disabled = true;
        }
    }

    // ==========================================
    // ORIENTATION SENSOR
    // ==========================================
    function setupOrientationSensor() {
        if (window.DeviceOrientationEvent) {
            if (typeof DeviceOrientationEvent.requestPermission === 'function') {
                orientationSupported = true;
            } else {
                window.addEventListener('deviceorientation', handleOrientationEvent, true);
                orientationSupported = true;
            }
        }
        if (!orientationSupported && metricCurrentAngle) {
            metricCurrentAngle.textContent = 'Orientation sensor unavailable';
        }
    }

    function handleOrientationEvent(event) {
        if (event.beta !== null && event.beta !== undefined && metricCurrentAngle) {
            metricCurrentAngle.textContent = `${Math.round(event.beta)}°`;
        } else if (metricCurrentAngle) {
            metricCurrentAngle.textContent = 'Sensor active (no data)';
        }
    }

    async function requestOrientationPermission() {
        if (typeof DeviceOrientationEvent?.requestPermission === 'function') {
            try {
                const response = await DeviceOrientationEvent.requestPermission();
                if (response === 'granted') {
                    window.addEventListener('deviceorientation', handleOrientationEvent, true);
                } else if (metricCurrentAngle) {
                    metricCurrentAngle.textContent = 'Sensor permission denied';
                }
            } catch (err) {
                console.error('Orientation permission error', err);
                if (metricCurrentAngle) metricCurrentAngle.textContent = 'Sensor error';
            }
        }
    }

    // ==========================================
    // PHASE 5: SESSION MANAGEMENT & WORKFLOW
    // ==========================================
    function normalizeSlug(region) {
        if (!region) return 'front';
        return region.trim().toLowerCase().replace(/[-\s]+/g, '_');
    }

    function formatRegionTitle(slug) {
        const titles = {
            'front': 'Front',
            'bonnet': 'Bonnet',
            'left_front_door': 'Left Front Door',
            'right_front_door': 'Right Front Door',
            'rear': 'Rear',
            'windshield': 'Windshield',
            'roof': 'Roof',
            'left_rear_door': 'Left Rear Door',
            'right_rear_door': 'Right Rear Door',
            'left_wheel': 'Front Left Wheel',
            'right_wheel': 'Front Right Wheel'
        };
        return titles[slug] || slug.replace(/_/g, ' ').toUpperCase();
    }

    async function initInspectionSession() {
        try {
            const res = await fetch('/api/inspections', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ vehicle_class: 'car' })
            });
            if (res.ok) {
                currentSession = await res.json();
                currentSession.completed_regions = [];
                currentSession.images = [];
                updateSessionUI();
            }
        } catch (err) {
            console.error('Failed to initialize inspection session:', err);
        }
    }

    function updateSessionUI() {
        if (!currentSession) return;

        if (sessionIdDisplay) sessionIdDisplay.textContent = currentSession.inspection_id || '---';
        if (vehicleIdDisplay) vehicleIdDisplay.textContent = currentSession.vehicle_id || '---';

        if (sessionStatusDisplay) {
            const status = currentSession.status || 'CREATED';
            sessionStatusDisplay.textContent = status;
            sessionStatusDisplay.className = `session-status-tag status-${status.toLowerCase()}`;
        }

        // Update Checklist and Progress
        const completed = currentSession.completed_regions || [];
        const completedCoreCount = CORE_REGIONS.filter(r => completed.includes(r)).length;
        const totalCore = CORE_REGIONS.length;

        if (trackerProgressCount) {
            trackerProgressCount.textContent = `${completedCoreCount} / ${totalCore} Completed`;
        }

        if (trackerProgressBarFill) {
            const pct = Math.round((completedCoreCount / totalCore) * 100);
            trackerProgressBarFill.style.width = `${pct}%`;
        }

        // Update checklist items
        if (trackerChecklist) {
            const items = trackerChecklist.querySelectorAll('.checklist-item');
            items.forEach(item => {
                const regSlug = item.getAttribute('data-region');
                const icon = item.querySelector('.chk-icon');
                if (completed.includes(regSlug)) {
                    item.classList.add('completed');
                    if (icon) icon.textContent = '✓';
                } else {
                    item.classList.remove('completed');
                    if (icon) icon.textContent = '○';
                }
            });
        }

        // Update region selection cards
        regionCards.forEach(card => {
            const slug = normalizeSlug(card.getAttribute('data-region') || '');
            const badge = card.querySelector('.region-badge');
            if (completed.includes(slug)) {
                card.classList.add('region-completed');
                if (badge) {
                    badge.textContent = '✓ Done';
                    badge.className = 'region-badge badge-done';
                }
            } else {
                card.classList.remove('region-completed');
                if (badge) {
                    badge.textContent = 'Ready';
                    badge.className = 'region-badge';
                }
            }
        });
    }

    async function selectInspectionRegion(regionName) {
        selectedRegion = regionName;
        hudTargetRegionName.textContent = selectedRegion.toUpperCase();
        if (mainUploadRegionLabel) {
            mainUploadRegionLabel.textContent = selectedRegion;
        }

        if (currentSession?.inspection_id) {
            try {
                const res = await fetch(`/api/inspections/${currentSession.inspection_id}/region`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ region: regionName })
                });
                if (res.ok) {
                    const data = await res.json();
                    currentSession.status = data.status;
                    currentSession.current_region = data.current_region;
                    updateSessionUI();
                }
            } catch (err) {
                console.warn('Could not sync active region with backend session:', err);
            }
        }
    }

    async function completeInspection() {
        if (!currentSession?.inspection_id) return;
        try {
            const res = await fetch(`/api/inspections/${currentSession.inspection_id}/complete`, {
                method: 'POST'
            });
            if (res.ok) {
                const summary = await res.json();
                currentSession.status = summary.status;
                updateSessionUI();
                showCompletionModal(summary);
            }
        } catch (err) {
            console.error('Error completing inspection:', err);
        }
    }

    function showCompletionModal(summary) {
        if (!completionModal) return;

        if (modalSessionInfo) {
            modalSessionInfo.textContent = `${summary.inspection_id} • ${summary.vehicle_id}`;
        }

        const isFull = summary.is_fully_completed;
        if (modalStatusBanner) {
            modalStatusBanner.className = isFull ? 'modal-status-banner' : 'modal-status-banner warning';
        }
        if (modalStatusTitle) {
            modalStatusTitle.textContent = isFull ? 'INSPECTION COMPLETED' : 'INSPECTION COMPLETED (PARTIAL)';
        }
        if (modalStatusDesc) {
            modalStatusDesc.textContent = isFull
                ? 'All core vehicle regions inspected and verified successfully.'
                : 'Inspection finished with some uninspected regions noted below.';
        }

        if (modalStatPhotos) {
            modalStatPhotos.textContent = summary.total_images || (summary.summary?.accepted_images_count ?? 0);
        }
        if (modalStatCompleted) {
            modalStatCompleted.textContent = `${summary.completed_regions?.length || 0} / 4`;
        }

        // Completed regions list
        if (modalCompletedList) {
            modalCompletedList.innerHTML = '';
            const completed = summary.completed_regions || [];
            if (completed.length === 0) {
                modalCompletedList.innerHTML = '<span style="color: var(--text-secondary); font-size: 11px;">None</span>';
            } else {
                completed.forEach(r => {
                    const span = document.createElement('span');
                    span.className = 'region-pill';
                    span.textContent = `✓ ${formatRegionTitle(r)}`;
                    modalCompletedList.appendChild(span);
                });
            }
        }

        // Missing regions list
        if (modalMissingList) {
            modalMissingList.innerHTML = '';
            const missing = summary.missing_regions || [];
            if (missing.length === 0) {
                if (modalMissingSection) modalMissingSection.style.display = 'none';
            } else {
                if (modalMissingSection) modalMissingSection.style.display = 'block';
                missing.forEach(r => {
                    const span = document.createElement('span');
                    span.className = 'region-pill missing';
                    span.textContent = `○ ${formatRegionTitle(r)}`;
                    modalMissingList.appendChild(span);
                });
            }
        }

        completionModal.classList.remove('hidden');
    }

    // ==========================================
    // REGION SELECTION BUTTONS
    // ==========================================
    regionCards.forEach(card => {
        card.addEventListener('click', async () => {
            const reg = card.getAttribute('data-region') || 'Front';
            await selectInspectionRegion(reg);
            await requestOrientationPermission();
            showScreen(screenCamera);
            startCamera();
        });
    });

    // ==========================================
    // BACK BUTTON
    // ==========================================
    btnBackToRegions.addEventListener('click', () => {
        stopCamera();
        showScreen(screenSelection);
    });

    // ==========================================
    // SIMULATE ALIGNMENT (demo override)
    // ==========================================
    if (btnToggleAlignment) {
        btnToggleAlignment.addEventListener('click', () => {
            captureReady = !captureReady;
            if (captureReady) {
                if (guidanceInstructionText) { guidanceInstructionText.textContent = '✓ POSITION CORRECT'; guidanceInstructionText.classList.add('correct'); }
                if (guidanceSubStatus) guidanceSubStatus.textContent = '✓ H-ALIGNED  |  ✓ V-ALIGNED  |  ✓ DIST OK';
                if (hudStatusIndicator) { hudStatusIndicator.textContent = 'CAPTURE READY'; hudStatusIndicator.className = 'status-correct'; }
                if (metricDistance) { metricDistance.textContent = 'CORRECT'; metricDistance.className = 'metric-value dist-ok'; }
                targetGuideBox && targetGuideBox.classList.add('correct');
                arrows.forEach(a => a.classList.remove('active'));
            } else {
                resetGuidanceHUD();
            }
            setCaptureButtonState(captureReady);
        });
    }

    // ==========================================
    // IMAGE CAPTURE (Phase 5 Inspection Capture)
    // ==========================================
    btnCaptureImage.addEventListener('click', () => {
        if (btnCaptureImage.disabled) return;

        // Flash animation
        cameraFlash.classList.remove('hidden');
        cameraFlash.classList.add('flash-active');
        setTimeout(() => { cameraFlash.classList.remove('flash-active'); cameraFlash.classList.add('hidden'); }, 300);

        // Grab frame as Blob & DataURL
        const tempCanvas = document.createElement('canvas');
        let width = 0, height = 0;

        if (!videoStream.classList.contains('hidden') && videoStream.videoWidth > 0) {
            width = videoStream.videoWidth;
            height = videoStream.videoHeight;
            tempCanvas.width = width; tempCanvas.height = height;
            tempCanvas.getContext('2d').drawImage(videoStream, 0, 0, width, height);
        } else if (!canvasFallback.classList.contains('hidden') && canvasFallback.width > 0) {
            width = canvasFallback.width;
            height = canvasFallback.height;
            tempCanvas.width = width; tempCanvas.height = height;
            tempCanvas.getContext('2d').drawImage(canvasFallback, 0, 0, width, height);
        } else {
            return;
        }

        const capturedDataUrl = tempCanvas.toDataURL('image/jpeg', 0.95);
        capturedImageDisplay.src = capturedDataUrl;
        previewRegionName.textContent = selectedRegion.toUpperCase();

        showScreen(screenPreview);
        stopCamera();

        // Convert canvas to blob and run real inspection quality assessment
        tempCanvas.toBlob((blob) => {
            if (blob) {
                runQualityAssessment(blob);
            }
        }, 'image/jpeg', 0.95);
    });

    // ==========================================
    // QUALITY ASSESSMENT INTEGRATION
    // ==========================================
    async function runQualityAssessment(imageBlob) {
        qualityProcessingOverlay.classList.remove('hidden');
        qualityResultBanner.classList.add('hidden');
        if (qualityProblemsContainer) qualityProblemsContainer.classList.add('hidden');
        qualityMetricsList.innerHTML = '';
        if (qualityScoreNum) qualityScoreNum.textContent = '--/100';
        if (qualityVerdictBadge) { qualityVerdictBadge.className = 'quality-verdict-badge'; qualityVerdictBadge.textContent = 'ANALYZING...'; }
        btnRetakeImage.style.display = 'none';
        btnContinueInspection.style.display = 'none';

        try {
            const formData = new FormData();
            formData.append('file', imageBlob, 'capture.jpg');

            const encodedRegion = encodeURIComponent(selectedRegion);

            // Prefer Phase 5 session capture endpoint if session is active
            let apiUrl = `/api/quality/assess?region=${encodedRegion}`;
            if (currentSession?.inspection_id) {
                apiUrl = `/api/inspections/${currentSession.inspection_id}/capture?region=${encodedRegion}`;
            }

            // 1. Run Quality Assessment / Capture
            const qualityResponse = await fetch(apiUrl, {
                method: 'POST',
                body: formData
            });

            if (!qualityResponse.ok) {
                throw new Error(`Server returned HTTP ${qualityResponse.status}`);
            }

            const data = await qualityResponse.json();

            // Update session state if session returned
            if (data.inspection_status && currentSession) {
                currentSession.status = data.inspection_status;
                if (data.completed_regions) {
                    currentSession.completed_regions = data.completed_regions;
                }
                updateSessionUI();
            }

            renderQualityResult(data);

        } catch (err) {
            console.error('Image Quality Assessment Error:', err);
            qualityProcessingOverlay.classList.add('hidden');

            qualityResultBanner.classList.remove('hidden');
            qualityResultBanner.className = 'quality-banner error';
            qualityBannerIcon.textContent = '✕';
            qualityBannerTitle.textContent = 'ASSESSMENT FAILED';
            qualityBannerSubtitle.textContent = 'Could not process quality checks. Please retry.';

            if (qualityVerdictBadge) {
                qualityVerdictBadge.className = 'quality-verdict-badge poor';
                qualityVerdictBadge.textContent = '✕ ERROR';
            }
            if (qualityScoreNum) {
                qualityScoreNum.className = 'score-num poor';
                qualityScoreNum.textContent = '0/100';
            }

            if (qualitySummaryTitle) qualitySummaryTitle.textContent = 'Inspection Error';
            if (qualitySummaryDesc) qualitySummaryDesc.textContent = 'Failed to analyze frame with backend server. Check connection and retry.';
            btnRetakeImage.style.display = 'inline-flex';
        }

        // 2. Run CarDD YOLO Damage Detection on the same image (Phase 6B)
        // Always runs regardless of quality assessment success/failure
        try {
            await runDamageDetection(imageBlob);
        } catch (dmgErr) {
            console.error('Damage detection error (isolated):', dmgErr);
        }
    }

    // ==========================================
    // CARDD DAMAGE DETECTION INTEGRATION (Phase 6B)
    // ==========================================
    async function runDamageDetection(imageBlob) {
        console.log('[DamageDetection] Starting CarDD YOLO inference on frame...');
        if (damageCountBadge) {
            damageCountBadge.textContent = '⏳ Analyzing vehicle image...';
            damageCountBadge.className = 'damage-count-badge';
        }
        if (damageItemsContainer) {
            damageItemsContainer.innerHTML = `
                <div class="damage-item-row" style="justify-content: center; color: var(--accent-cyan); font-size: 13px;">
                    <span>⏳ Running YOLOv11 damage detection (CarDD weights)...</span>
                </div>
            `;
        }

        try {
            const damageFormData = new FormData();
            damageFormData.append('file', imageBlob, 'inspection_frame.jpg');

            console.log('[DamageDetection] Sending POST /api/damages/detect?confidence=0.15');
            const res = await fetch('/api/damages/detect?confidence=0.15', {
                method: 'POST',
                body: damageFormData
            });

            console.log(`[DamageDetection] Backend response status: HTTP ${res.status}`);

            if (res.ok) {
                const damageData = await res.json();
                console.log('[DamageDetection] Received predictions:', damageData);
                renderDamageResults(damageData);
            } else {
                console.warn('[DamageDetection] API returned HTTP error:', res.status);
                if (damageCountBadge) countBadgeError();
                if (damageItemsContainer) {
                    damageItemsContainer.innerHTML = `
                        <div class="damage-item-row" style="justify-content: center; color: var(--accent-danger); font-size: 13px;">
                            <span>Unable to process image. Please try again.</span>
                        </div>
                    `;
                }
            }
        } catch (err) {
            console.error('[DamageDetection] Network or server error:', err);
            if (damageCountBadge) {
                damageCountBadge.textContent = 'Detection Error';
                damageCountBadge.className = 'damage-count-badge';
            }
            if (damageItemsContainer) {
                damageItemsContainer.innerHTML = `
                    <div class="damage-item-row" style="justify-content: center; color: var(--accent-danger); font-size: 13px;">
                        <span>Unable to process image. Please check connection and try again.</span>
                    </div>
                `;
            }
        }
    }

    function renderDamageResults(damageData) {
        if (!damageDetectionCard || !damageItemsContainer || !damageCountBadge) return;

        const count = damageData.total_damages || (damageData.damages ? damageData.damages.length : 0);
        const damages = damageData.damages || [];

        if (count > 0) {
            damageCountBadge.textContent = `${count} Damage${count > 1 ? 's' : ''} Detected`;
            damageCountBadge.className = 'damage-count-badge has-damages';
        } else {
            damageCountBadge.textContent = '✓ No damage detected';
            damageCountBadge.className = 'damage-count-badge';
        }

        damageItemsContainer.innerHTML = '';

        // Draw bounding boxes on canvas overlay
        const bboxCanvas = document.getElementById('damage-bbox-canvas');
        if (bboxCanvas && capturedImageDisplay) {
            const ctx = bboxCanvas.getContext('2d');
            const drawBBoxes = () => {
                bboxCanvas.width = capturedImageDisplay.naturalWidth || capturedImageDisplay.clientWidth || 640;
                bboxCanvas.height = capturedImageDisplay.naturalHeight || capturedImageDisplay.clientHeight || 480;
                ctx.clearRect(0, 0, bboxCanvas.width, bboxCanvas.height);

                damages.forEach(d => {
                    if (!d.bbox) return;
                    const { x1, y1, x2, y2 } = d.bbox;
                    const color = d.color_hex || '#00F2FE';
                    const confPct = Math.round((d.confidence || 0) * 100);
                    const label = `${(d.damage_type || 'Damage').replace(/_/g, ' ').toUpperCase()} ${confPct}%`;

                    // Draw box
                    ctx.strokeStyle = color;
                    ctx.lineWidth = Math.max(3, Math.round(bboxCanvas.width / 350));
                    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

                    // Draw semi-transparent box fill
                    ctx.fillStyle = `${color}22`;
                    ctx.fillRect(x1, y1, x2 - x1, y2 - y1);

                    // Draw label badge
                    ctx.font = 'bold 16px Outfit, sans-serif';
                    const textMetrics = ctx.measureText(label);
                    const textWidth = textMetrics.width;
                    const badgeHeight = 26;
                    const badgeY = Math.max(0, y1 - badgeHeight);

                    ctx.fillStyle = color;
                    ctx.fillRect(x1, badgeY, textWidth + 14, badgeHeight);

                    ctx.fillStyle = '#FFFFFF';
                    ctx.fillText(label, x1 + 7, badgeY + 18);
                });
            };

            if (capturedImageDisplay.complete && capturedImageDisplay.naturalWidth > 0) {
                drawBBoxes();
            } else {
                capturedImageDisplay.onload = drawBBoxes;
            }
        }

        if (damages.length === 0) {
            damageItemsContainer.innerHTML = `
                <div class="damage-item-row" style="justify-content: center; color: var(--text-secondary); font-size: 13px;">
                    <span>Clean panel. No visible structural damage, dents, or scratches found.</span>
                </div>
            `;
            return;
        }

        damages.forEach(d => {
            const row = document.createElement('div');
            row.className = 'damage-item-row';
            const color = d.color_hex || '#00F2FE';
            const confPct = Math.round((d.confidence || 0) * 100);
            const area = d.area_percentage ? `${d.area_percentage}% of frame` : '';
            const typeLabel = (d.damage_type || 'Damage').replace(/_/g, ' ');

            row.innerHTML = `
                <div class="damage-item-left">
                    <span class="damage-color-dot" style="background-color: ${color}; color: ${color};"></span>
                    <span class="damage-name">${typeLabel}</span>
                </div>
                <div class="damage-details">
                    <span class="damage-conf-tag">${confPct}% Confidence</span>
                    <span class="damage-area-tag">${area}</span>
                </div>
            `;
            damageItemsContainer.appendChild(row);
        });
    }

    function renderQualityResult(data) {
        qualityProcessingOverlay.classList.add('hidden');

        const isGood = data.accepted === true;
        const score = data.quality_score || 0;
        const checks = data.checks || {};
        const metrics = data.metrics || {};

        // 1. Verdict & Score Badges
        if (qualityVerdictBadge) {
            qualityVerdictBadge.className = isGood ? 'quality-verdict-badge good' : 'quality-verdict-badge poor';
            qualityVerdictBadge.textContent = isGood ? '✓ GOOD' : '✕ POOR';
        }
        if (qualityScoreNum) {
            qualityScoreNum.className = isGood ? 'score-num good' : 'score-num poor';
            qualityScoreNum.textContent = `${score}/100`;
        }

        // 2. Banner
        qualityResultBanner.classList.remove('hidden');
        if (isGood) {
            qualityResultBanner.className = 'quality-banner success';
            qualityBannerIcon.textContent = '✓';
            qualityBannerTitle.textContent = 'IMAGE ACCEPTED';
            qualityBannerSubtitle.textContent = data.saved_image?.filename
                ? `Attached to session: ${data.saved_image.filename}`
                : 'Image quality meets inspection standards';
        } else {
            qualityResultBanner.className = 'quality-banner error';
            qualityBannerIcon.textContent = '✕';
            qualityBannerTitle.textContent = 'IMAGE QUALITY POOR';
            qualityBannerSubtitle.textContent = 'Please address issues and retake the photo';
        }

        // 3. Problems List (if rejected)
        if (qualityProblemsContainer && qualityProblemsList) {
            qualityProblemsList.innerHTML = '';
            if (!isGood && data.issues && data.issues.length > 0) {
                data.issues.forEach(issue => {
                    const li = document.createElement('li');
                    li.className = 'problem-item';
                    li.innerHTML = `<span class="problem-icon">✕</span> <span>${issue}</span>`;
                    qualityProblemsList.appendChild(li);
                });
                qualityProblemsContainer.classList.remove('hidden');
            } else {
                qualityProblemsContainer.classList.add('hidden');
            }
        }

        // 4. Detailed Checklist Rows
        qualityMetricsList.innerHTML = '';
        const checkRows = [
            {
                name: 'Sharpness (Blur)',
                ok: checks.blur ? checks.blur.passed : true,
                desc: checks.blur ? `Laplacian: ${metrics.blur_score}` : ''
            },
            {
                name: 'Brightness',
                ok: checks.brightness ? checks.brightness.passed : true,
                desc: checks.brightness ? `Mean: ${metrics.brightness}` : ''
            },
            {
                name: 'Shadow Exposure',
                ok: checks.underexposure ? checks.underexposure.passed : true,
                desc: checks.underexposure ? `${(metrics.dark_pixel_ratio * 100).toFixed(1)}% dark pixels` : ''
            },
            {
                name: 'Highlight Exposure',
                ok: checks.overexposure ? checks.overexposure.passed : true,
                desc: checks.overexposure ? `${(metrics.bright_pixel_ratio * 100).toFixed(1)}% bright pixels` : ''
            },
            {
                name: 'Resolution',
                ok: checks.resolution ? checks.resolution.passed : true,
                desc: metrics.resolution ? `${metrics.resolution.width}×${metrics.resolution.height} px` : ''
            },
            {
                name: 'Vehicle Framing',
                ok: checks.framing ? checks.framing.passed : true,
                desc: checks.framing ? `Match: ${(metrics.framing_score * 100).toFixed(0)}%` : ''
            },
            {
                name: 'Contrast',
                ok: checks.contrast ? checks.contrast.passed : true,
                desc: checks.contrast ? `Std Dev: ${metrics.contrast_score}` : ''
            }
        ];

        checkRows.forEach(r => {
            const row = document.createElement('div');
            row.className = 'metric-row';
            row.innerHTML = `
                <span class="metric-row-name">
                    <span>${r.ok ? '✓' : '✕'}</span>
                    <span>${r.name}</span>
                </span>
                <span class="metric-row-status ${r.ok ? 'status-ok' : 'status-fail'}">${r.desc}</span>
            `;
            qualityMetricsList.appendChild(row);
        });

        // 5. Recommendation Text
        if (qualityExplanationIcon) {
            qualityExplanationIcon.textContent = isGood ? '✅' : '💡';
        }
        if (qualitySummaryTitle) qualitySummaryTitle.textContent = isGood ? 'Inspection Verified' : 'Recommendation:';
        if (qualitySummaryDesc) qualitySummaryDesc.textContent = data.recommendation || (isGood ? 'Image quality acceptable' : 'Retake image.');

        // 6. Action buttons
        btnRetakeImage.style.display = 'inline-flex';
        if (isGood) {
            btnContinueInspection.style.display = 'inline-flex';
        } else {
            btnContinueInspection.style.display = 'none';
        }
    }

    // RETAKE flow: return to camera preserving all states
    btnRetakeImage.addEventListener('click', () => {
        showScreen(screenCamera);
        startCamera();
    });

    // CONTINUE flow: advance to next uninspected region or back to selection
    btnContinueInspection.addEventListener('click', async () => {
        const completed = currentSession?.completed_regions || [];
        const nextCoreRegion = CORE_REGIONS.find(r => !completed.includes(r));

        if (nextCoreRegion) {
            const nextTitle = formatRegionTitle(nextCoreRegion);
            await selectInspectionRegion(nextTitle);
            showScreen(screenCamera);
            startCamera();
        } else {
            // All core completed — return to selection dashboard
            showScreen(screenSelection);
        }
    });

    // COMPLETE INSPECTION button
    if (btnCompleteInspectionUI) {
        btnCompleteInspectionUI.addEventListener('click', () => {
            completeInspection();
        });
    }

    // NEW SESSION buttons
    if (btnNewInspection) {
        btnNewInspection.addEventListener('click', () => {
            initInspectionSession();
        });
    }

    if (btnModalNewInspection) {
        btnModalNewInspection.addEventListener('click', () => {
            if (completionModal) completionModal.classList.add('hidden');
            initInspectionSession();
            showScreen(screenSelection);
        });
    }

    if (btnModalClose) {
        btnModalClose.addEventListener('click', () => {
            if (completionModal) completionModal.classList.add('hidden');
        });
    }

    // ==========================================
    // MODE SWITCHING (Live Camera vs Upload Image)
    // ==========================================
    function switchInspectionMode(mode) {
        currentMode = mode;
        if (mode === 'camera') {
            btnModeCamera?.classList.add('active');
            btnModeUpload?.classList.remove('active');
            uploadModeContainer?.classList.add('hidden');

            mainBtnModeCamera?.classList.add('active');
            mainBtnModeUpload?.classList.remove('active');
            if (mainBtnModeCamera) {
                const pill = mainBtnModeCamera.querySelector('.main-mode-pill');
                if (pill) pill.textContent = 'Active';
            }
            if (mainBtnModeUpload) {
                const pill = mainBtnModeUpload.querySelector('.main-mode-pill');
                if (pill) pill.textContent = 'Select';
            }
            mainUploadSection?.classList.add('hidden');

            // Re-enable camera elements
            if (targetGuideBox) targetGuideBox.style.display = 'flex';
            if (hudStatusIndicator) {
                hudStatusIndicator.textContent = 'POSITIONING';
                hudStatusIndicator.className = 'status-positioning';
            }
            if (screenCamera.classList.contains('active')) {
                startCamera();
            }
        } else {
            btnModeUpload?.classList.add('active');
            btnModeCamera?.classList.remove('active');
            uploadModeContainer?.classList.remove('hidden');

            mainBtnModeUpload?.classList.add('active');
            mainBtnModeCamera?.classList.remove('active');
            if (mainBtnModeUpload) {
                const pill = mainBtnModeUpload.querySelector('.main-mode-pill');
                if (pill) pill.textContent = 'Active';
            }
            if (mainBtnModeCamera) {
                const pill = mainBtnModeCamera.querySelector('.main-mode-pill');
                if (pill) pill.textContent = 'Select';
            }
            mainUploadSection?.classList.remove('hidden');

            // Pause camera in upload mode
            stopCamera();
            if (targetGuideBox) targetGuideBox.style.display = 'none';
            if (guidanceInstructionText) {
                guidanceInstructionText.textContent = 'SELECT OR DROP A VEHICLE IMAGE TO INSPECT';
                guidanceInstructionText.classList.remove('correct');
            }
            if (guidanceSubStatus) guidanceSubStatus.textContent = 'Supported: JPG, JPEG, PNG, WEBP';
            if (hudStatusIndicator) {
                hudStatusIndicator.textContent = 'UPLOAD MODE';
                hudStatusIndicator.className = 'status-positioning';
            }
            if (detectionBBox) detectionBBox.classList.add('hidden');
            arrows.forEach(a => a.classList.remove('active'));
        }
    }

    if (btnModeCamera) {
        btnModeCamera.addEventListener('click', (e) => {
            e.stopPropagation();
            switchInspectionMode('camera');
        });
    }

    if (btnModeUpload) {
        btnModeUpload.addEventListener('click', (e) => {
            e.stopPropagation();
            switchInspectionMode('upload');
        });
    }

    if (mainBtnModeCamera) {
        mainBtnModeCamera.addEventListener('click', (e) => {
            e.stopPropagation();
            switchInspectionMode('camera');
        });
    }

    if (mainBtnModeUpload) {
        mainBtnModeUpload.addEventListener('click', (e) => {
            e.stopPropagation();
            switchInspectionMode('upload');
        });
    }

    // ==========================================
    // MAIN HOME SCREEN UPLOAD DROPZONE
    // ==========================================
    if (mainHomeBrowseBtn && mainHomeFileInput) {
        mainHomeBrowseBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            mainHomeFileInput.value = '';
            mainHomeFileInput.click();
        });
    }

    if (mainHomeDropzone && mainHomeFileInput) {
        mainHomeDropzone.addEventListener('click', (e) => {
            if (e.target.closest('#main-home-browse-btn') || e.target.closest('#main-home-submit-btn')) return;
            mainHomeFileInput.value = '';
            mainHomeFileInput.click();
        });

        ['dragenter', 'dragover'].forEach(eventName => {
            mainHomeDropzone.addEventListener(eventName, (e) => {
                e.preventDefault();
                e.stopPropagation();
                mainHomeDropzone.classList.add('dragover');
            }, false);
        });

        ['dragleave', 'drop'].forEach(eventName => {
            mainHomeDropzone.addEventListener(eventName, (e) => {
                e.preventDefault();
                e.stopPropagation();
                mainHomeDropzone.classList.remove('dragover');
            }, false);
        });

        mainHomeDropzone.addEventListener('drop', (e) => {
            const dt = e.dataTransfer;
            const files = dt.files;
            if (files && files.length > 0) {
                handleMainHomeFile(files[0]);
            }
        });
    }

    if (mainHomeFileInput) {
        mainHomeFileInput.addEventListener('change', (e) => {
            if (e.target.files && e.target.files.length > 0) {
                handleMainHomeFile(e.target.files[0]);
            }
        });
    }

    function handleMainHomeFile(file) {
        if (!file) return;
        const validTypes = ['image/jpeg', 'image/jpg', 'image/png', 'image/webp'];
        const ext = file.name.split('.').pop().toLowerCase();
        const validExts = ['jpg', 'jpeg', 'png', 'webp'];

        if (!validTypes.includes(file.type) && !validExts.includes(ext)) {
            alert('Please select a valid image file (JPG, JPEG, PNG, or WEBP).');
            return;
        }

        selectedUploadFile = file;

        if (mainHomeFilenameText) {
            mainHomeFilenameText.textContent = `Selected: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
        }

        // Show thumbnail preview of selected image
        if (mainHomeThumbPreview) {
            const thumbReader = new FileReader();
            thumbReader.onload = (e) => {
                mainHomeThumbPreview.src = e.target.result;
                mainHomeThumbPreview.style.display = 'block';
            };
            thumbReader.readAsDataURL(file);
        }

        if (mainHomeFilePreviewStrip) {
            mainHomeFilePreviewStrip.classList.remove('hidden');
        }
    }

    if (mainHomeSubmitBtn) {
        mainHomeSubmitBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            if (!selectedUploadFile) {
                alert('Please choose an image file first.');
                return;
            }
            processUploadedImage(selectedUploadFile);
        });
    }

    // ==========================================
    // UPLOAD IMAGE FILE HANDLING (Option 2)
    // ==========================================
    if (btnBrowseFile && imageFileInput) {
        btnBrowseFile.addEventListener('click', (e) => {
            e.stopPropagation();
            imageFileInput.value = '';
            imageFileInput.click();
        });
    }

    if (uploadDropzone && imageFileInput) {
        uploadDropzone.addEventListener('click', (e) => {
            // Avoid triggering when clicking child buttons
            if (e.target.closest('#btn-browse-file') || e.target.closest('#btn-submit-uploaded-image')) return;
            imageFileInput.value = '';
            imageFileInput.click();
        });

        // Drag & Drop events
        ['dragenter', 'dragover'].forEach(eventName => {
            uploadDropzone.addEventListener(eventName, (e) => {
                e.preventDefault();
                e.stopPropagation();
                uploadDropzone.classList.add('dragover');
            }, false);
        });

        ['dragleave', 'drop'].forEach(eventName => {
            uploadDropzone.addEventListener(eventName, (e) => {
                e.preventDefault();
                e.stopPropagation();
                uploadDropzone.classList.remove('dragover');
            }, false);
        });

        uploadDropzone.addEventListener('drop', (e) => {
            const dt = e.dataTransfer;
            const files = dt.files;
            if (files && files.length > 0) {
                handleSelectedImageFile(files[0]);
            }
        });
    }

    if (imageFileInput) {
        imageFileInput.addEventListener('change', (e) => {
            if (e.target.files && e.target.files.length > 0) {
                handleSelectedImageFile(e.target.files[0]);
            }
        });
    }

    function handleSelectedImageFile(file) {
        if (!file) return;
        const validTypes = ['image/jpeg', 'image/jpg', 'image/png', 'image/webp'];
        const ext = file.name.split('.').pop().toLowerCase();
        const validExts = ['jpg', 'jpeg', 'png', 'webp'];

        if (!validTypes.includes(file.type) && !validExts.includes(ext)) {
            alert('Please select a valid image file (JPG, JPEG, PNG, or WEBP).');
            return;
        }

        selectedUploadFile = file;

        if (uploadFilenameText) {
            uploadFilenameText.textContent = `Selected: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
        }

        // Show thumbnail preview of selected image
        if (uploadThumbPreview) {
            const thumbReader = new FileReader();
            thumbReader.onload = (e) => {
                uploadThumbPreview.src = e.target.result;
                uploadThumbPreview.style.display = 'block';
            };
            thumbReader.readAsDataURL(file);
        }

        if (uploadFilePreviewStrip) {
            uploadFilePreviewStrip.classList.remove('hidden');
        }
    }

    if (btnSubmitUploadedImage) {
        btnSubmitUploadedImage.addEventListener('click', (e) => {
            e.stopPropagation();
            if (!selectedUploadFile) {
                alert('Please choose an image file first.');
                return;
            }

            processUploadedImage(selectedUploadFile);
        });
    }

    function processUploadedImage(file) {
        // Read file into image preview display
        const reader = new FileReader();
        reader.onload = (e) => {
            capturedImageDisplay.src = e.target.result;
            previewRegionName.textContent = selectedRegion.toUpperCase();
            showScreen(screenPreview);
            stopCamera();

            // Run existing damage and quality assessment pipeline on the file blob
            runQualityAssessment(file);
        };
        reader.readAsDataURL(file);
    }

    // ── Boot ───────────────────────────────────────────────────────────────────
    setupOrientationSensor();
    initInspectionSession();
});

