(function () {
  var researchButton = document.getElementById('researchRunBtn');
  var researchStatus = document.getElementById('researchRunStatus');
  if (researchButton && researchStatus) {
    var randomStateInput = document.getElementById('researchRandomState');
    var testSizeInput = document.getElementById('researchTestSize');
    researchButton.addEventListener('click', function () {
      var randomState = Number(randomStateInput.value);
      var testSize = Number(testSizeInput.value);
      if (!Number.isInteger(randomState) || !(testSize > 0 && testSize < 1)) {
        researchStatus.className = 'alert alert-danger mt-3';
        researchStatus.textContent = 'Random state harus bilangan bulat dan proporsi test harus antara 0 dan 1.';
        return;
      }
      researchButton.disabled = true;
      researchButton.textContent = 'Benchmark berjalan: 7 konfigurasi × 5 fold...';
      researchStatus.textContent = 'Cross-validation hanya menggunakan training set. Test set ditahan untuk evaluasi final.';

      fetch('/api/research/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ random_state: randomState, test_size: testSize })
      })
        .then(function (response) {
          return response.json().then(function (result) {
            if (!response.ok || !result.ok) {
              throw new Error(result.error || 'Benchmark penelitian gagal.');
            }
            return result;
          });
        })
        .then(function (result) {
          var best = result.candidate_results.find(function (candidate) {
            return candidate.name === result.best_configuration;
          });
          researchStatus.className = 'alert alert-success mt-3';
          researchStatus.textContent =
            'Selesai. Model terbaik: ' + result.best_configuration +
            ' · Macro F1 CV ' + best.f1_macro_mean.toFixed(4) +
            ' ± ' + best.f1_macro_std.toFixed(4) +
            ' · Split train/test ' + result.split.n_train + '/' + result.split.n_test +
            '. Memuat hasil...';
          window.setTimeout(function () { window.location.reload(); }, 1200);
        })
        .catch(function (error) {
          researchStatus.className = 'alert alert-danger mt-3';
          researchStatus.textContent = 'Benchmark gagal: ' + error.message;
          researchButton.disabled = false;
          researchButton.textContent = 'Jalankan 7 eksperimen + seleksi model terbaik';
        });
    });
  }

})();