// ============================================================
// Пневмония демо — фронтенд логика
// Очаква window.PREDICTIONS (генериран от generate_predictions.py):
//   {
//     stats: { total, correct, accuracy, confusion_matrix, per_class, classes },
//     predictions: { "filename.jpeg": { true, pred, probs: {NORMAL, PNEUMONIA} }, ... }
//   }
// ============================================================

(function () {
  "use strict";

  const data = window.PREDICTIONS;
  if (!data || !data.stats || !data.predictions) {
    document.body.insertAdjacentHTML(
      "afterbegin",
      '<div style="padding:20px;background:#7f1d1d;color:#fff;text-align:center">' +
        "Грешка: predictions.js не е зареден. Пуснете " +
        "<code>python generate_predictions.py</code> първо." +
        "</div>"
    );
    return;
  }

  const stats = data.stats;
  const preds = data.predictions;

  // ----- 1. Попълване на статистиките -----
  const fmtPct = (v) => (v * 100).toFixed(2) + "%";

  document.getElementById("stats-total").textContent = stats.total;
  document.getElementById("stats-accuracy").textContent = fmtPct(stats.accuracy);
  document.getElementById("stats-correct").textContent =
    stats.correct + " правилни от " + stats.total;

  document.getElementById("stats-p-recall").textContent = fmtPct(
    stats.per_class.PNEUMONIA.recall
  );
  document.getElementById("stats-p-precision").textContent = fmtPct(
    stats.per_class.PNEUMONIA.precision
  );
  document.getElementById("stats-n-recall").textContent = fmtPct(
    stats.per_class.NORMAL.recall
  );

  const cm = stats.confusion_matrix;
  document.getElementById("cm-nn").textContent = cm.NORMAL.NORMAL;
  document.getElementById("cm-np").textContent = cm.NORMAL.PNEUMONIA;
  document.getElementById("cm-pn").textContent = cm.PNEUMONIA.NORMAL;
  document.getElementById("cm-pp").textContent = cm.PNEUMONIA.PNEUMONIA;

  // Визуално маркиране на диагоналните клетки
  document.getElementById("cm-nn").style.background = "rgba(74, 222, 128, 0.12)";
  document.getElementById("cm-pp").style.background = "rgba(74, 222, 128, 0.12)";
  document.getElementById("cm-np").style.background = "rgba(248, 113, 113, 0.08)";
  document.getElementById("cm-pn").style.background = "rgba(248, 113, 113, 0.08)";

  // ----- 2. Drop zone + file input -----
  const dropZone = document.getElementById("drop-zone");
  const fileInput = document.getElementById("file-input");
  const resultArea = document.getElementById("result-area");
  const previewImg = document.getElementById("preview-img");
  const filenameEl = document.getElementById("filename");
  const matchStatus = document.getElementById("match-status");
  const predValue = document.getElementById("pred-value");
  const predTrue = document.getElementById("pred-true");
  const probNormalFill = document.getElementById("prob-normal-fill");
  const probPneumoniaFill = document.getElementById("prob-pneumonia-fill");
  const probNormalPct = document.getElementById("prob-normal-pct");
  const probPneumoniaPct = document.getElementById("prob-pneumonia-pct");
  const resetBtn = document.getElementById("reset-btn");

  dropZone.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });

  ["dragenter", "dragover"].forEach((evt) =>
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropZone.classList.add("dragging");
    })
  );
  ["dragleave", "drop"].forEach((evt) =>
    dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropZone.classList.remove("dragging");
    })
  );

  dropZone.addEventListener("drop", (e) => {
    const file = e.dataTransfer.files && e.dataTransfer.files[0];
    if (file) handleFile(file);
  });

  fileInput.addEventListener("change", () => {
    const file = fileInput.files && fileInput.files[0];
    if (file) handleFile(file);
  });

  resetBtn.addEventListener("click", () => {
    resultArea.classList.add("hidden");
    fileInput.value = "";
    previewImg.removeAttribute("src");
  });

  function handleFile(file) {
    if (!file.type.startsWith("image/")) {
      alert("Моля, изберете изображение.");
      return;
    }
    const reader = new FileReader();
    reader.onload = (e) => {
      previewImg.src = e.target.result;
      filenameEl.textContent = file.name;
      showPrediction(file.name);
      resultArea.classList.remove("hidden");
      resultArea.scrollIntoView({ behavior: "smooth", block: "center" });
    };
    reader.readAsDataURL(file);
  }

  function showPrediction(filename) {
    const entry = preds[filename];

    if (!entry) {
      matchStatus.className = "unknown";
      matchStatus.innerHTML =
        "⚠️ Този файл не е в предварително изчисления тестов набор. " +
        "За реална предикция използвайте файл от <code>chest_xray/test/</code>.";
      predValue.className = "pred-value unknown";
      predValue.textContent = "— няма данни —";
      predTrue.textContent = "";
      setBar(probNormalFill, probNormalPct, 0);
      setBar(probPneumoniaFill, probPneumoniaPct, 0);
      return;
    }

    matchStatus.className = "known";
    matchStatus.innerHTML =
      "✓ Намерено в тестовия набор — показваме реалния изход на модела.";

    const pred = entry.pred;
    predValue.className = "pred-value " + pred.toLowerCase();
    predValue.textContent = pred;

    const correct = pred === entry.true;
    predTrue.innerHTML =
      "Истински клас: <strong>" +
      entry.true +
      "</strong> — " +
      (correct
        ? '<span class="ok">правилно ✓</span>'
        : '<span class="bad">грешно ✗</span>');

    setBar(probNormalFill, probNormalPct, entry.probs.NORMAL);
    setBar(probPneumoniaFill, probPneumoniaPct, entry.probs.PNEUMONIA);
  }

  function setBar(fillEl, pctEl, value) {
    // value е 0..1
    const pct = Math.max(0, Math.min(1, value)) * 100;
    fillEl.style.width = pct.toFixed(1) + "%";
    pctEl.textContent = pct.toFixed(2) + "%";
  }

  // ----- 3. Галерия с примерни изображения -----
  // Избираме по няколко правилно класифицирани от всеки клас
  const gallery = document.getElementById("gallery");
  const samples = pickSamples(preds, 8);

  samples.forEach((name) => {
    const entry = preds[name];
    const item = document.createElement("div");
    item.className = "gallery-item";
    item.title = "Кликнете, за да видите резултата";

    const img = document.createElement("img");
    // Относителен път към файловете в chest_xray — работи когато
    // страницата се отваря от ../web/ или се сервира от корена на проекта.
    img.src = "../chest_xray/chest_xray/test/" + entry.true + "/" + name;
    img.alt = name;
    img.loading = "lazy";

    const label = document.createElement("div");
    label.className = "g-label";
    label.innerHTML =
      '<span class="tag ' +
      entry.true.toLowerCase() +
      '">' +
      entry.true +
      "</span><br/>" +
      name;

    item.appendChild(img);
    item.appendChild(label);

    item.addEventListener("click", () => {
      previewImg.src = img.src;
      filenameEl.textContent = name;
      showPrediction(name);
      resultArea.classList.remove("hidden");
      resultArea.scrollIntoView({ behavior: "smooth", block: "center" });
    });

    gallery.appendChild(item);
  });

  function pickSamples(preds, count) {
    const names = Object.keys(preds);
    const normals = names.filter((n) => preds[n].true === "NORMAL");
    const pneum = names.filter((n) => preds[n].true === "PNEUMONIA");
    const half = Math.floor(count / 2);
    const step1 = Math.max(1, Math.floor(normals.length / half));
    const step2 = Math.max(1, Math.floor(pneum.length / (count - half)));
    const out = [];
    for (let i = 0; i < half && i * step1 < normals.length; i++) {
      out.push(normals[i * step1]);
    }
    for (let i = 0; i < count - half && i * step2 < pneum.length; i++) {
      out.push(pneum[i * step2]);
    }
    return out;
  }
})();
