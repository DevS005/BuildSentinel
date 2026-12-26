# BuildSentinel: Four-Week Daily Development Checklist

**Your goal:** Deliver a Docker-based Ubuntu pilot that processes one video source, identifies possible PPE violations and restricted-zone entry, and saves incidents with snapshots.

**Schedule:** 20 working days, approximately 4–5 hours per day.

**Core scope:** people, helmets, high-visibility vests, restricted zones, dashboard, incident history and JSON/CSV exports.

**Defer:** fire/smoke, structural monitoring, spills, distance estimation, robot control, physical sensors and multi-camera support. Raspberry Pi/Jetson deployment comes after this pilot.

**Daily submission:** Commit your code and write three short notes: what works, what you tested, and what remains blocked. Start each day by resolving blocking failures from the previous day.

---

## Week 1 — Correct the existing application and package it

### Day 1 — Run and understand the project

- Run the existing image demo and dashboard on Ubuntu.
- Record the OS, CPU, RAM and runtime versions.
- Trace one image through detection, rules and visualisation.
- Measure baseline processing time and memory.
- Create a prioritised issue list.
- Agree the pilot’s supported conditions and evaluation targets with your supervisor.

**Deliverable:** `docs/baseline.md`, initial measurements and issue list.

**Done when:** You can reproduce one result and explain the processing pipeline.

### Day 2 — Verify models and fix label handling

- Record model sources, licences, checksums and actual class labels.
- Replace substring matching with explicit label mappings.
- Preserve negative labels such as `no-vest` and `no-helmet`.
- Add tests for positive, negative and conflicting labels.

**Deliverable:** Model manifest, corrected label mappings and regression tests.

**Done when:** A helmet plus `no-vest` never produces a compliant result. Unknown model provenance is clearly recorded.

### Day 3 — Add uncertainty and validate inputs

- Add `COMPLIANT`, `NON_COMPLIANT` and `UNKNOWN` states.
- Use unknown/unavailable for insufficient visibility or missing models.
- Prevent simulated telemetry from independently confirming hazards.
- Validate image uploads, sample IDs and zone polygons.
- Disable deferred detectors and hide the unvalidated safety score.

**Deliverable:** Corrected status logic, input validation and tests.

**Done when:** Missing models cannot produce green compliance; invalid inputs return clear errors without crashing.

### Day 4 — Build the Docker deployment

- Add a CPU Dockerfile, `.dockerignore` and pinned dependencies.
- Add `compose.yaml` and `.env.example`.
- Configure non-root execution and persistent storage.
- Document how model files are supplied and verified.
- Use a production web server and localhost binding.

**Deliverable:** A working Docker Compose deployment.

**Done when:** The application starts through Docker without application Python packages on the host.

### Day 5 — Verify installation and prepare test footage

- Test installation in a clean Ubuntu environment.
- Test missing model files and invalid configuration.
- Recreate containers and verify persistent settings survive.
- Write startup, shutdown and troubleshooting instructions.
- Separate authorised footage into development and held-out evaluation sets.
- Demonstrate Week 1 results to your supervisor.

**Deliverable:** Installation guide, test-footage inventory and Week 1 evidence.

**Week 1 acceptance**

- Documented Docker startup works.
- Core label and uncertainty tests pass.
- Invalid inputs fail safely.
- Configuration survives container recreation.
- Evaluation targets and reference hardware are agreed.

---

## Week 2 — Continuous video and incident generation

### Day 6 — Create the processing worker

- Separate continuous inference from web request handlers.
- Load models once in the worker.
- Add worker heartbeat and readiness status.
- Publish results with camera, session, frame ID and timestamps.
- Prevent multiple browser viewers from creating duplicate inference loops.

**Deliverable:** Dedicated perception worker and result schema.

**Done when:** Two browser clients use the same processing loop.

### Day 7 — Support recorded video reliably

- Add recording start, stop and end-of-file handling.
- Preserve source timestamps for event logic.
- Bound buffering and define live/playback behaviour.
- Clear session state when a recording changes or restarts.
- Run a 30-minute recording.

**Deliverable:** Recording adapter and playback test results.

**Done when:** The recording completes without an unhandled error or growing backlog.

### Day 8 — Add RTSP camera support

- Add a configurable RTSP source.
- Implement timeout and reconnection.
- Show connected, disconnected and reconnecting states.
- Reset tracking state after reconnection.
- Keep credentials out of logs and source control.

**Deliverable:** RTSP adapter and disconnect/reconnect test.

**Done when:** In a controlled test, loss is visible within 10 seconds and processing resumes within 30 seconds after the source returns.

**Scope checkpoint:** If RTSP blocks progress, agree a recording-only pilot with your supervisor and mark live-camera support unfinished.

### Day 9 — Implement worker association and zone rules

- Associate PPE detections with individual workers.
- Ensure a PPE item is not assigned to multiple workers.
- Add temporary person tracking within each session.
- Store camera-specific zone polygons.
- Detect zone entry using the person’s bottom-centre point.
- Test boundaries, overlapping workers and partial visibility.

**Deliverable:** Worker reports, zone intrusion logic and behaviour tests.

**Done when:** Worker association and zone-boundary cases have predictable, tested outcomes.

### Day 10 — Create persistent incidents

- Require repeated evidence before opening an incident.
- Add incident opening, updating and resolution.
- Add repeated-notification cooldown.
- Save timestamps, camera/session, rule, model/configuration versions and snapshots.
- Keep acknowledgement separate from resolution.
- Demonstrate Week 2 results.

**Deliverable:** Persistent incident records and replay tests.

**Week 2 acceptance**

- A sustained violation creates one ongoing incident.
- Zone exit and re-entry behave consistently.
- Source changes clear previous tracking state.
- Playback processing speed does not change event decisions.
- Supported sources run without unbounded buffering.

---

## Week 3 — Dashboard, exports and evaluation

### Day 11 — Connect the dashboard to current worker results

- Display annotated frames and matching detection results.
- Show source status, processing age and model availability.
- Mark results stale when the worker stops publishing.
- Detect frame/result mismatches.
- Display unknown states clearly.

**Deliverable:** Dashboard connected to worker output.

**Done when:** Frames and metrics match, and stopped processing becomes visibly stale within five seconds.

### Day 12 — Add zone editing and incident review

- Add zone creation, editing and deletion.
- Persist zone changes.
- Show incident history and snapshots.
- Add filters for time, camera and incident type.
- Add acknowledgement without resolving active incidents.

**Deliverable:** Zone management and incident-review interface.

**Done when:** A user can configure a zone, review an incident and acknowledge it; changes survive restart.

### Day 13 — Add exports and storage management

- Export filtered incidents as JSON and CSV.
- Include UTC timestamps and version identifiers.
- Verify exported values against stored records.
- Add configurable evidence retention.
- Add backup and restore.
- Handle failed snapshot writes explicitly.

**Deliverable:** Exports, retention configuration and backup/restore procedure.

**Done when:** Exports match the database, restored data is usable, and unsaved evidence is never reported as saved.

### Day 14 — Label the evaluation set

- Prepare at least six independent clips totalling 30 minutes.
- Include at least 10 PPE-violation episodes.
- Include at least 10 zone-intrusion episodes.
- Include at least 10 minutes of normal activity.
- Include occlusion, compliant workers and zone-boundary cases.
- Label event intervals and PPE visibility.
- Freeze the test set before final evaluation.

**Deliverable:** Evaluation manifest, labels and matching rules.

**Done when:** Another person can identify the expected events without relying on application predictions.

### Day 15 — Run accuracy and performance evaluation

- Measure correct alerts, false alerts and missed events.
- Report PPE and zone results separately.
- Include unknown and unassessable cases.
- Count duplicate incidents as false alerts.
- Measure throughput, delay and RAM on the reference host.
- Record failures and prioritise release-blocking fixes.
- Demonstrate Week 3 results.

**Deliverable:** Reproducible evaluation script and results report.

**Week 3 acceptance**

- Dashboard and stored evidence match.
- Persistence and exports pass.
- Each proposed target has a measured pass/fail result.
- Results identify the exact models, configuration and hardware.

**Proposed targets, agreed on Day 1:**

- Event precision **≥90%**.
- Event recall **≥85%**.
- Processing speed **≥3 frames/second** for one 720p source.
- **95% of decoded frames publish results within two seconds**, with incident-confirmation delay reported separately.

This small evaluation supports a limited pilot; it does not establish general site-safety reliability.

---

## Week 4 — Reliability, fixes and handover

### Day 16 — Test failures and access controls

- Test camera loss, worker termination and container restart.
- Test malformed uploads and missing models.
- Test full-disk and read-only-storage conditions.
- Keep localhost access as the default.
- Protect settings and evidence before enabling LAN access.
- Redact credentials and restrict camera connections to configured sources.

**Deliverable:** Failure-test report and deployment access configuration.

**Done when:** Failures produce accurate unavailable/degraded states without falsely claiming successful processing or recording.

### Day 17 — Run the four-hour reliability test

- Run continuous processing for four hours.
- Log memory, processing age, incident counts and errors.
- Include a source interruption and recovery.
- Check for duplicate incidents and orphaned snapshots.
- Test restoration of a backup.

**Deliverable:** Reliability measurements and recovery evidence.

**Done when:** There is no unhandled crash or steadily growing backlog, and backup restoration succeeds.

### Day 18 — Fix blockers and prepare edge deployment notes

- Fix the highest-priority correctness and reliability defects.
- Rerun tests affected by your changes.
- Re-evaluate detection changes using fresh held-out footage where possible.
- Make device, resolution and source settings configurable.
- Verify CPU execution without CUDA.
- Document Raspberry Pi/Jetson dependencies and unverified assumptions.

**Deliverable:** Release-candidate fixes and edge preparation notes.

**Done when:** Blocking defects are resolved or explicitly recorded, and shared detection/rule logic is separated from platform-specific execution.

**Do not start a hardware port this week.**

### Day 19 — Package the release and test clean installation

- Tag the release candidate and record the image digest.
- Finish installation, operator and troubleshooting guides.
- Include model sources, licences and checksums.
- Document backup, restore, retention and known limitations.
- Install the release in a clean Ubuntu environment.
- Recheck startup, processing, incident export and restart persistence.

**Deliverable:** Complete release-candidate package.

**Done when:** Someone unfamiliar with your implementation can follow the instructions successfully.

### Day 20 — Demonstrate and hand over

- Demonstrate Docker startup.
- Process a recording and, if included, an authorised RTSP camera.
- Create a zone and show a matching intrusion incident.
- Show PPE results, including unknown cases.
- Review a snapshot, acknowledge an incident and export its record.
- Restart containers and verify history survives.
- Demonstrate stale status and recovery.
- Present evaluation results, limitations and the next-stage backlog.
- Record supervisor acceptance and remaining actions.

**Deliverable:** Final release, demonstration recording and handover record.

**Final acceptance:** The supervisor can install and operate the pilot, verify its evidence, and identify which targets passed or failed.

---

## Final submission package

- Repository link and release tag.
- Docker image digest and Compose configuration.
- Installation and operator guides.
- Model inventory, licences and checksums.
- Automated tests and results.
- Evaluation labels, script and report.
- Performance and four-hour reliability results.
- Demonstration recording.
- Known limitations and unresolved issues.
- Raspberry Pi/Jetson preparation notes.
- Supervisor acceptance record.

**If time runs short:** defer interface polish and optional features. Preserve correct label handling, unknown/stale states, Docker reproducibility, incident evidence, persistence and evaluation. If required checks remain unsuccessful, label the delivery a prototype and state the failed checks clearly.
