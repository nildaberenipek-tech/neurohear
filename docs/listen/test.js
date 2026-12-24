"use strict";
const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);

function shuffle(list) {
  const a = [...list];
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

// Lower case, no punctuation, and "cok" counts as "çok".
function words(text) {
  return text.toLocaleLowerCase("tr").replace(/ı/g, "i")
    .normalize("NFD").replace(/\p{M}/gu, "")
    .replace(/['’]/g, "").replace(/[^\p{L}\p{N}]+/gu, " ").trim().split(" ").filter(Boolean);
}

function countCorrect(truth, heard) {
  const left = words(heard);
  return words(truth).filter((w) => {
    const i = left.indexOf(w);
    if (i >= 0) left.splice(i, 1);
    return i >= 0;
  }).length;
}

// Group A hears odd sentences noisy and even ones cleaned; group B the reverse.
// Each block holds one sentence of every kind and condition, so getting used to the
// sound over time cannot favour either condition.
function makePlan(items, group) {
  const cells = [];
  for (const type of ["meaningful", "nonsense"]) {
    const own = items.filter((s) => s.type === type);
    for (const condition of ["noisy", "ai"]) {
      const parity = (condition === "noisy") === (group === "A") ? 0 : 1;
      cells.push(shuffle(own.filter((_, i) => i % 2 === parity)).map((s) => ({ ...s, condition })));
    }
  }
  return cells[0].flatMap((_, b) => shuffle(cells.map((c) => ({ ...c[b], block: b + 1 }))));
}

const group = ["A", "B"].includes(params.get("g")) ? params.get("g") : Math.random() < 0.5 ? "A" : "B";
const code = Array.from(crypto.getRandomValues(new Uint8Array(4)), (b) => b.toString(16).padStart(2, "0")).join("");
const practice = STIMULI.items.filter((s) => s.type === "practice").map((s) => ({ ...s, condition: "ai", block: 0 }));
const plan = makePlan(STIMULI.items, group);
const results = [];
let queue = practice, position = 0, age = "", audio = null;

$("example").hidden = !STIMULI.example;

function show(id) {
  for (const s of document.querySelectorAll("section")) s.hidden = s.id !== id;
  window.scrollTo(0, 0);
}

function play(src, button, after) {
  const label = button.textContent;
  button.disabled = true;
  button.textContent = "Çalıyor...";
  audio = new Audio(src);
  audio.onended = () => { button.textContent = label; after(); };
  const failed = () => { button.textContent = "Ses açılamadı, tekrar dene"; button.disabled = false; };
  audio.onerror = failed;
  audio.play().catch(failed);
}

for (const r of document.querySelectorAll("[name=age]")) r.onchange = () => {
  $("parent-row").hidden = r.value !== "under18";
  $("parent").required = r.value === "under18";
};
$("consent-form").onsubmit = (e) => {
  e.preventDefault();
  age = new FormData(e.target).get("age");
  window.onbeforeunload = (ev) => ev.preventDefault();
  show("volume");
};
$("volume-play").onclick = () => play("audio/volume.wav", $("volume-play"), () => {
  $("volume-play").disabled = false;
  $("volume-next").disabled = false;
});
$("volume-next").onclick = () => (practice.length ? startTrial() : show("ready"));
$("ready-next").onclick = () => { queue = plan; position = 0; startTrial(); };

function startTrial() {
  const practising = queue === practice;
  $("count").textContent = `${practising ? "Alıştırma" : "Cümle"} ${position + 1} / ${queue.length}`;
  $("progress").max = queue.length;
  $("progress").value = position;
  $("answer").value = "";
  $("answer").disabled = $("send").disabled = true;
  $("answer-form").hidden = false;
  $("feedback").hidden = true;
  $("play").disabled = $("play").hidden = false;
  $("play").textContent = "Cümleyi çal";
  show("trial");
  $("play").focus();
}

$("play").onclick = () => play(queue[position].files[queue[position].condition], $("play"), () => {
  $("play").hidden = true;
  $("answer").disabled = $("send").disabled = false;
  $("answer").focus();
});

$("answer-form").onsubmit = (e) => {
  e.preventDefault();
  if ($("send").disabled) return;
  const s = queue[position], heard = $("answer").value.trim();
  if (queue === practice) {
    $("answer-form").hidden = true;
    $("truth").textContent = s.text;
    $("replay").disabled = false;
    $("feedback").hidden = false;
    $("next").focus();
    return;
  }
  results.push({ code, example: STIMULI.example, group, age, snr: STIMULI.snr, spread: STIMULI.spread,
    trial: position + 1, block: s.block, sentence: s.id, type: s.type, condition: s.condition,
    correct: countCorrect(s.text, heard), total: words(s.text).length, truth: s.text, heard });
  advance();
};
$("replay").onclick = () => play(queue[position].files[queue[position].condition], $("replay"),
  () => { $("replay").disabled = false; });
$("next").onclick = () => { if (audio) audio.pause(); $("replay").textContent = "Tekrar dinle"; advance(); };

function advance() {
  position++;
  if (position < queue.length) return startTrial();
  if (queue === practice) return show("ready");
  $("code").textContent = code;
  $("share").hidden = !(navigator.canShare && navigator.canShare({ files: [resultFile()] }));
  show("done");
}

function resultFile() {
  // A leading = + - @ would run as a formula in a spreadsheet.
  const cell = (v) => `"${String(v).replace(/^[=+\-@]/, "'$&").replace(/"/g, '""').replace(/\s+/g, " ")}"`;
  const rows = [Object.keys(results[0]), ...results.map(Object.values)];
  const text = "\ufeff" + rows.map((r) => r.map(cell).join(",")).join("\r\n") + "\r\n";
  return new File([text], `neurohear_${code}.csv`, { type: "text/csv" });
}
$("download").onclick = () => {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(resultFile());
  link.download = `neurohear_${code}.csv`;
  link.click();
  window.onbeforeunload = null;
};
$("share").onclick = () => navigator.share({ files: [resultFile()] })
  .then(() => { window.onbeforeunload = null; }).catch(() => {});
