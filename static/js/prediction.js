(function () {
  var sequenceInput = document.getElementById('seqInput');
  var predictButton = document.getElementById('predictBtn');
  var output = document.getElementById('predictResult');
  var scanArea = document.getElementById('dnaScanArea');
  var dnaStrip = document.getElementById('dnaStrip');
  var lengthOutput = document.getElementById('seqLen');
  var experimentSelect = document.getElementById('experimentSelect');
  var classOrder = ['EI', 'IE', 'N'];
  var classColors = { EI: '#3b82f6', IE: '#10b981', N: '#ef4444' };
  var reducedMotionQuery = window.matchMedia('(prefers-reduced-motion: reduce)');

  if (!sequenceInput || !predictButton || !output) return;

  function motionReduced() {
    return reducedMotionQuery.matches;
  }

  function updateLength() {
    if (lengthOutput) {
      lengthOutput.textContent = sequenceInput.value.replace(/\s/g, '').length;
    }
  }

  sequenceInput.addEventListener('input', updateLength);
  updateLength();

  function escapeHtml(character) {
    return character.replace(/[&<>"']/g, function (match) {
      return {
        '&': '&amp;',
        '<': '&lt;',
        '>': '&gt;',
        '"': '&quot;',
        "'": '&#39;'
      }[match];
    });
  }

  function highlightMotifs(sequence) {
    var labels = new Array(sequence.length);
    var index;

    for (index = 0; index < sequence.length - 1; index += 1) {
      if (!labels[index] && !labels[index + 1] &&
          sequence.slice(index, index + 2) === 'AG') {
        labels[index] = 'acceptor';
        labels[index + 1] = 'acceptor';
        index += 1;
      }
    }

    for (index = 0; index < sequence.length - 1; index += 1) {
      if (!labels[index] && !labels[index + 1] &&
          sequence.slice(index, index + 2) === 'GT') {
        labels[index] = 'donor';
        labels[index + 1] = 'donor';
        index += 1;
      }
    }

    return sequence.split('').map(function (character, characterIndex) {
      var safeCharacter = escapeHtml(character);
      var motif = labels[characterIndex];
      return motif
        ? '<span class="motif-' + motif + '">' + safeCharacter + '</span>'
        : safeCharacter;
    }).join('');
  }

  function playScan(sequence, callback) {
    if (motionReduced() || !scanArea || !dnaStrip) {
      callback();
      return;
    }

    scanArea.style.display = 'block';
    dnaStrip.replaceChildren();

    var spans = sequence.split('').map(function (base) {
      var span = document.createElement('span');
      span.textContent = base;
      dnaStrip.appendChild(span);
      return span;
    });
    var scanLine = scanArea.querySelector('.scan-line');
    var scanDistance = Math.max(0, scanArea.clientWidth - 2);
    var interval = 1400 / Math.max(spans.length, 1);
    var litIndex = 0;

    if (scanLine) {
      scanLine.style.setProperty('--scan-distance', scanDistance + 'px');
      scanLine.style.animation = 'none';
      void scanLine.offsetWidth;
      scanLine.style.animation = 'scan-sweep 1400ms ease-in-out forwards';
    }

    var timer = window.setInterval(function () {
      if (litIndex >= spans.length) {
        window.clearInterval(timer);
        window.setTimeout(callback, 300);
        return;
      }

      spans[litIndex].classList.add('lit', 'lit-' + sequence[litIndex]);
      litIndex += 1;
    }, interval);
  }

  function animateNumber(element, target, suffix, duration) {
    var start = window.performance.now();

    function frame(now) {
      var progress = Math.min((now - start) / duration, 1);
      var eased = 1 - Math.pow(1 - progress, 3);
      element.textContent = (target * eased).toFixed(2) + suffix;
      if (progress < 1) window.requestAnimationFrame(frame);
    }

    window.requestAnimationFrame(frame);
  }

  function renderResult(data) {
    var label = classOrder.indexOf(data.prediction) >= 0 ? data.prediction : null;
    if (!label || !data.probabilities || typeof data.window !== 'string') {
      throw new Error('Respons prediksi dari server tidak valid.');
    }

    var confidence = Number(data.confidence) * 100;
    var runBadge = '';
    if (data.experiment_id) {
      runBadge = '<span class="badge-class badge-N" style="font-size:10px">RUN #' +
                 data.experiment_id + '</span>';
    }
    var resultMarkup =
      '<div class="alert alert-success mt-2 d-flex align-items-center gap-2 flex-wrap">' +
        '<span>Hasil:</span>' +
        '<span class="badge-class badge-' + label + ' pulse-once result-badge">' + label + '</span>' +
        '<span>· Confidence <b class="conf-target">0.00%</b></span>' +
        runBadge +
      '</div>' +
      '<p class="small text-muted mb-2">Window (60 nt) — motif ' +
        '<span class="motif-acceptor">AG</span> / ' +
        '<span class="motif-donor">GT</span> di-highlight:</p>' +
      '<p class="seq-mono result-sequence">' + highlightMotifs(data.window) + '</p>';

    classOrder.forEach(function (className) {
      var value = Number(data.probabilities[className]);
      if (!Number.isFinite(value)) value = 0;
      var percent = Math.max(0, Math.min(100, value * 100));
      resultMarkup +=
        '<div class="d-flex justify-content-between align-items-center mb-1 mt-2">' +
          '<span class="badge-class badge-' + className + '">' + className + '</span>' +
          '<b class="probability-target" data-target="' + percent.toFixed(2) + '">0.00%</b>' +
        '</div>' +
        '<div class="progress mb-2" role="progressbar" aria-label="Probabilitas ' +
          className + '" aria-valuemin="0" aria-valuemax="100" aria-valuenow="' +
          percent.toFixed(2) + '">' +
          '<div class="progress-bar" data-target="' + percent.toFixed(2) +
            '" style="width:0%;background-color:' + classColors[className] + '"></div>' +
        '</div>';
    });

    output.innerHTML = resultMarkup;
    var confidenceOutput = output.querySelector('.conf-target');

    if (motionReduced()) {
      confidenceOutput.textContent = confidence.toFixed(2) + '%';
      output.querySelectorAll('.probability-target').forEach(function (element) {
        element.textContent = Number(element.dataset.target).toFixed(2) + '%';
      });
      output.querySelectorAll('.progress-bar').forEach(function (bar) {
        bar.style.width = bar.dataset.target + '%';
      });
      return;
    }

    window.requestAnimationFrame(function () {
      confidenceOutput.textContent = '0.00%';
      animateNumber(confidenceOutput, confidence, '%', 900);
      output.querySelectorAll('.probability-target').forEach(function (element) {
        animateNumber(element, Number(element.dataset.target), '%', 900);
      });
      output.querySelectorAll('.progress-bar').forEach(function (bar) {
        bar.style.width = bar.dataset.target + '%';
      });
    });
  }

  function showError(message) {
    var alert = document.createElement('div');
    alert.className = 'alert alert-danger';
    alert.textContent = message;
    output.replaceChildren(alert);
  }

  function requestPrediction(sequence) {
    var experimentId = null;
    if (experimentSelect) {
      var parsed = parseInt(experimentSelect.value, 10);
      if (!isNaN(parsed)) experimentId = parsed;
    }

    fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        sequence: sequence,
        experiment_id: experimentId
      })
    })
      .then(function (response) {
        return response.json().then(function (result) {
          if (!response.ok || !result.ok) {
            throw new Error(result.error || 'Prediksi tidak dapat diproses.');
          }
          return result;
        });
      })
      .then(renderResult)
      .catch(function (error) {
        showError(error.message || 'Prediksi tidak dapat diproses.');
      })
      .then(function () {
        scanArea.style.display = 'none';
        predictButton.disabled = false;
        predictButton.innerHTML = '<i data-lucide="scan-search"></i> Klasifikasikan sekuens';
        if (window.lucide) window.lucide.createIcons();
      });
  }

  predictButton.addEventListener('click', function () {
    var sequence = sequenceInput.value.replace(/\s/g, '').toUpperCase();
    if (sequence.length !== 60) {
      showError('Sekuens harus tepat 60 nukleotida.');
      return;
    }

    predictButton.disabled = true;
    predictButton.textContent = 'Memindai sekuens...';
    output.replaceChildren();

    if (motionReduced()) {
      requestPrediction(sequence);
      return;
    }

    var start = Math.floor((sequence.length - 60) / 2);
    playScan(sequence.slice(start, start + 60), function () {
      requestPrediction(sequence);
    });
  });
})();