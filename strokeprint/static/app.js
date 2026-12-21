const $ = (id) => document.getElementById(id);
const slots = [...document.querySelectorAll(".slot")];
const UNREACHABLE = "Could not reach the server. Check your connection and try again.";
const TIMED_OUT = "The server took too long to answer. Try again.";
const TOO_LARGE = "That photo is too large. Take it again at a lower resolution.";
const UNAVAILABLE = "The server cannot take the request right now. Try again in a moment.";
// A photo is answered in a few seconds; past this the page stops waiting and says so.
const PATIENCE_MS = 60000;
const DETAIL = {
  same: "Its shape matches the three references. Treat this as a second opinion, not proof.",
  different: "Its shape does not match the three references.",
  not_sure: "",
};
// Issued by the server at each Start over and kept only in this page's memory. The header goes
// with every call, even before the first token: other sites cannot send it at all.
let token = "none";
const EMPTY = { slots: [null, null, null], ready: false, message: "", retake: [], kind: "" };
// The last reference status the server sent; redrawn when a call fails and changes nothing.
let status = EMPTY;
// Mutations and checks run in selection order. Start over invalidates queued work immediately.
let generation = 0;
let queue = Promise.resolve();

function enqueue(action) {
  const current = generation;
  queue = queue.then(() => {
    if (current === generation) return action(current);
  }).catch(() => showNotice(UNAVAILABLE));
}

async function send(url, file, label) {
  $("working").textContent = label;
  try {
    // The photo goes as the raw body so the server keeps it in memory.
    const response = await fetch(url, {
      method: "POST",
      body: file,
      headers: { "X-Session": token },
      signal: AbortSignal.timeout(PATIENCE_MS),
    });
    if (!response.headers.get("content-type")?.includes("application/json")) {
      // Something in front of the server answered (a proxy's 413 or 502), not the server.
      return { ok: false, message: response.status === 413 ? TOO_LARGE : UNAVAILABLE };
    }
    return await response.json();
  } catch (error) {
    return error.name === "TimeoutError" ? { ok: false, message: TIMED_OUT } : null;
  } finally {
    $("working").textContent = "";
  }
}

function showNotice(text) {
  $("notice").textContent = text;
  if (text) $("notice").scrollIntoView({ block: "center" });
}

function showSlot(slot, crop, kind, note) {
  slot.querySelector("img")?.remove();
  slot.classList.remove("good", "bad", "busy");
  if (kind) slot.classList.add(kind);
  slot.classList.toggle("filled", Boolean(crop));
  if (crop) {
    const img = document.createElement("img");
    img.className = "crop";
    img.src = crop;
    img.alt = `Cleaned ${slot.querySelector(".slot-name").textContent.toLowerCase()}`;
    slot.querySelector(".slot-name").after(img);
  }
  slot.querySelector(".slot-note").textContent = note;
}

function render(reply) {
  status = reply;
  slots.forEach((slot, i) => {
    const crop = reply.slots[i];
    const retake = reply.retake.includes(i + 1);
    const why = reply.kind === "copy" ? "Same signing as another reference." : "Does not match the others.";
    showSlot(slot, crop, crop ? (retake ? "bad" : "good") : "", !crop ? "" : retake ? why : "Usable");
  });
  $("agreement").textContent = reply.message;
  $("agreement").className = reply.ready ? "good" : reply.retake.length ? "bad" : "";
  $("check").hidden = !reply.ready;
  $("check-hint").hidden = reply.ready;
}

function clearResult() {
  $("result").hidden = true;
  $("query").removeAttribute("src");
  $("refs").replaceChildren();
  $("verdict").textContent = "";
  $("verdict-detail").textContent = "";
}

function sessionEnded(reply) {
  generation++;
  token = "none";
  render(EMPTY);
  clearResult();
  showNotice(reply.message);
}

async function addReference(slot, file, current) {
  const n = Number(slot.dataset.slot);
  showNotice("");
  clearResult();
  showSlot(slot, null, "busy", "Reading the photo");
  const reply = await send(`/api/reference/${n}`, file, `Reading reference ${n}`);
  // Start over was pressed while this photo was on its way: the reply is for an ended session.
  if (current !== generation) return;
  if (reply?.expired) return sessionEnded(reply);
  if (!reply?.slots) {
    showNotice(reply?.message ?? UNREACHABLE);
    render(status);
    return;
  }
  render(reply);
  if (!reply.ok) {
    showSlot(slot, reply.crop, "bad", reply.problem);
    $("agreement").textContent = reply.problem;
    $("agreement").className = "bad";
  } else if (!reply.message) {
    $("agreement").textContent = `Reference ${n} is usable.`;
    $("agreement").className = "";
  }
}

async function checkSignature(file, current) {
  showNotice("");
  clearResult();
  const reply = await send("/api/check", file, "Checking the signature");
  if (current !== generation) return;
  if (reply?.expired) return sessionEnded(reply);
  // Without three matching references the server sends its own view of them: show it.
  if (reply?.status) render(reply.status);
  if (!reply?.verdict && !reply?.problem) {
    showNotice(reply?.message ?? UNREACHABLE);
    return;
  }
  $("verdict-box").className = `verdict ${reply.verdict ?? "problem"}`;
  $("verdict").textContent = reply.verdict ? reply.message : reply.problem;
  $("verdict-detail").textContent = reply.verdict ? DETAIL[reply.verdict] : "";
  $("query").hidden = $("query-title").hidden = !reply.crop;
  if (reply.crop) $("query").src = reply.crop;
  $("refs").replaceChildren();
  $("refs-compared").hidden = !reply.verdict;
  if (reply.verdict) {
    for (const [i, crop] of reply.references.entries()) {
      const img = document.createElement("img");
      img.className = "crop";
      img.src = crop;
      img.alt = `Reference ${i + 1}`;
      $("refs").append(img);
    }
  }
  $("result").hidden = false;
  // Moving focus to the answer makes screen readers read it and scrolls it into view.
  $("verdict").focus();
}

function restart() {
  generation++;
  clearResult();
  render(EMPTY);
  showNotice("");
  enqueue(async (current) => {
    const reply = await send("/api/reset", null, "Starting over");
    if (current !== generation) return;
    token = reply?.token ?? "none";
    if (!reply?.ok) showNotice(reply?.message ?? UNREACHABLE);
  });
}

function onFile(input, handle) {
  input.addEventListener("change", () => {
    const file = input.files[0];
    input.value = "";
    if (file) enqueue((current) => handle(file, current));
  });
}

function onDrop(target, handle) {
  target.addEventListener("dragover", (event) => {
    event.preventDefault();
    target.classList.add("over");
  });
  target.addEventListener("dragleave", () => target.classList.remove("over"));
  target.addEventListener("drop", (event) => {
    event.preventDefault();
    target.classList.remove("over");
    const file = event.dataTransfer.files[0];
    if (file) enqueue((current) => handle(file, current));
  });
}

for (const slot of slots) {
  onFile(slot.querySelector("input"), (file, current) => addReference(slot, file, current));
  onDrop(slot, (file, current) => addReference(slot, file, current));
}
onFile($("check").querySelector("input"), checkSignature);
onDrop($("check"), checkSignature);
// A file dropped beside a target would otherwise replace the page and end the session.
window.addEventListener("dragover", (event) => event.preventDefault());
window.addEventListener("drop", (event) => event.preventDefault());
$("reset").addEventListener("click", restart);

// A freshly opened page starts a new session.
restart();
