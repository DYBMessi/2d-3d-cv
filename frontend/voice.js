() => {
  let phase = "idle";
  let attempt;
  let stopControl;
  let observer;
  let timer;
  let released;

  const button = () => document.querySelector("#voice-hold");
  function show(state, message) {
    phase = state;
    button().dataset.state = state;
    button().setAttribute("aria-pressed", state === "recording");
    document.querySelector("#voice-feedback").textContent = message;
  }

  function finish(message) {
    window.clearTimeout(timer);
    observer?.disconnect();
    attempt = undefined;
    show("idle", message);
  }

  function release(cancelled) {
    if (phase === "requesting") {
      finish(cancelled ? "录音已取消。" : "请允许麦克风访问，然后按住说话。");
    } else if (phase === "starting") {
      released = true;
    } else if (phase === "recording") {
      show(cancelled ? "cancelling" : "transcribing", cancelled ? "正在取消录音…" : "正在转写…");
      stopControl.click();
      timer = window.setTimeout(() => finish("录音处理超时，请重新录音或直接输入。"), 20_000);
    }
  }

  async function start() {
    if (phase !== "idle") return;
    if (!navigator.mediaDevices?.getUserMedia) {
      finish("麦克风需要 HTTPS 或 localhost，也可以直接输入。");
      return;
    }
    const startControl = document.querySelector("#voice-audio .record-button");
    stopControl = document.querySelector("#voice-audio .stop-button");
    if (!startControl || !stopControl) {
      finish("录音控件正在加载，请稍后再试。");
      return;
    }

    const current = {};
    attempt = current;
    released = false;
    show("requesting", "正在连接麦克风…");
    try {
      const permissionStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      permissionStream.getTracks().forEach(track => track.stop());
    } catch (error) {
      if (attempt === current) {
        finish(error.name === "NotAllowedError"
          ? "麦克风权限被拒绝。允许访问后可重试，也可以直接输入。"
          : "麦克风无法打开，请检查设备或直接输入。");
      }
      return;
    }
    if (attempt !== current) return;

    show("starting", "正在连接麦克风…");
    observer = new MutationObserver(() => {
      if (stopControl.style.display !== "flex") return;
      observer.disconnect();
      window.clearTimeout(timer);
      show("recording", "正在录音，松开后转写。");
      if (released) release(true);
    });
    observer.observe(stopControl, { attributes: true, attributeFilter: ["style"] });
    timer = window.setTimeout(() => finish("麦克风未开始录音，请重试或直接输入。"), 4_000);
    startControl.click();
  }

  document.addEventListener("pointerdown", event => {
    const target = event.target.closest("#voice-hold");
    if (!target || !event.isPrimary || event.button !== 0 || phase !== "idle") return;
    event.preventDefault();
    target.focus();
    target.setPointerCapture(event.pointerId);
    start();
  });
  document.addEventListener("pointerup", event => {
    if (event.isPrimary && event.target.closest("#voice-hold")) release(false);
  });
  for (const name of ["pointercancel", "lostpointercapture"]) {
    document.addEventListener(name, event => {
      if (event.isPrimary && event.target.closest("#voice-hold")) release(true);
    });
  }
  const isHoldKey = event => event.code === "Space" || event.code === "Enter";
  document.addEventListener("keydown", event => {
    if (event.key === "Escape") release(true);
    if (!isHoldKey(event) || !event.target.closest("#voice-hold")) return;
    event.preventDefault();
    if (!event.repeat) start();
  });
  document.addEventListener("keyup", event => {
    if (isHoldKey(event) && event.target.closest("#voice-hold")) {
      event.preventDefault();
      release(false);
    }
  });
  window.addEventListener("blur", () => release(true));
  document.addEventListener("voice-transcription-finished", event => {
    if (phase === "transcribing" || phase === "cancelling") finish(event.detail);
  });
}
