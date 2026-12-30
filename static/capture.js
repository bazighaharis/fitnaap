// FitNaap camera: sends frames to Python for live checks, then auto-captures.
// Python decides when the photo is good; this file only runs the camera and the countdown.

const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const message = document.getElementById('message');
const frameBox = document.getElementById('frame');
const countBox = document.getElementById('count');
const stepLabel = document.getElementById('step');
const title = document.getElementById('title');

let view = 'front';      // 'front' first, then 'side'
let goodInARow = 0;      // how many checks passed one after another
let busy = false;        // stops checks during the countdown

function grabFrame(width) {
  const scale = width / video.videoWidth;
  canvas.width = width;
  canvas.height = video.videoHeight * scale;
  canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
  return new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.85));
}

let lastSpoken = '';
function speak(text) {
  // Voice guidance: speak only when the instruction changes
  if (text === lastSpoken || !window.speechSynthesis) return;
  lastSpoken = text;
  speechSynthesis.cancel();
  speechSynthesis.speak(new SpeechSynthesisUtterance(text));
}

function say(text, ok) {
  if (ok && text.startsWith('Perfect')) text = `Perfect, ${USER_NAME}, hold still`;
  message.textContent = text;
  speak(text);
  frameBox.classList.toggle('border-green-400', ok);
  frameBox.classList.toggle('border-white/40', !ok);
}

async function checkLoop() {
  if (!busy && video.videoWidth) {
    const form = new FormData();
    form.append('frame', await grabFrame(320));   // small frame = fast check
    form.append('view', view);
    try {
      const res = await (await fetch('/api/check', { method: 'POST', body: form })).json();
      say(res.message, res.ok);
      goodInARow = res.ok ? goodInARow + 1 : 0;
      if (goodInARow >= 2) await countdownAndCapture();
    } catch (e) {
      // Also reached when the capture or measuring request fails: start checking again
      busy = false;
      goodInARow = 0;
      countBox.classList.add('hidden');
      say('Connection problem, retrying…', false);
    }
  }
  setTimeout(checkLoop, 400);
}

async function countdownAndCapture() {
  busy = true;
  countBox.classList.remove('hidden');
  for (const n of [3, 2, 1]) {
    countBox.textContent = n;
    speak(String(n));
    await new Promise(r => setTimeout(r, 800));
  }
  countBox.classList.add('hidden');

  const form = new FormData();
  form.append('photo', await grabFrame(960));    // bigger photo = better measurement
  form.append('view', view);
  const res = await (await fetch('/api/capture', { method: 'POST', body: form })).json();
  goodInARow = 0;

  if (!res.ok) {                                  // user moved during countdown
    say(res.message + ' · trying again', false);
    busy = false;
    return;
  }

  if (view === 'front') {
    view = 'side';
    stepLabel.textContent = 'PHOTO 2 OF 2 · SIDE';
    title.textContent = 'Now turn sideways';
    say('Turn to your side', false);
    busy = false;
  } else {
    say('Measuring… please wait', true);
    const done = await (await fetch('/api/measure', { method: 'POST' })).json();
    if (done.ok) window.location = done.next;
    else { alert(done.message); window.location = '/capture'; }
  }
}

navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: 1280, height: 960 } })
  .then(stream => { video.srcObject = stream; checkLoop(); })
  .catch(() => say('Please allow camera access', false));
