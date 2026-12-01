(function () {
  var zone = document.getElementById('dropZone');
  var input = document.getElementById('fileInput');
  var button = document.getElementById('uploadBtn');
  var label = document.getElementById('fileName');
  var result = document.getElementById('uploadResult');
  var form = document.getElementById('uploadForm');
  if (!zone || !input || !button || !form) return;

  var idleLabel = '<i data-lucide="shield-check"></i> Unggah & validasi';

  zone.addEventListener('click', function () { input.click(); });
  zone.addEventListener('keydown', function (event) {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      input.click();
    }
  });
  zone.addEventListener('dragover', function (event) {
    event.preventDefault();
    zone.classList.add('drag-active');
  });
  zone.addEventListener('dragleave', function () { zone.classList.remove('drag-active'); });
  zone.addEventListener('drop', function (event) {
    event.preventDefault();
    zone.classList.remove('drag-active');
    if (event.dataTransfer.files.length) {
      input.files = event.dataTransfer.files;
      updateFileName();
    }
  });
  input.addEventListener('change', updateFileName);

  function updateFileName() {
    var file = input.files[0];
    if (file) {
      label.textContent = file.name + ' · ' + (file.size / 1024).toFixed(1) + ' KB';
      button.disabled = false;
    } else {
      label.textContent = 'Belum ada file dipilih';
      button.disabled = true;
    }
  }

  function showError(text) {
    var message = document.createElement('div');
    message.className = 'alert alert-danger';
    message.textContent = 'Unggahan gagal: ' + text;
    result.replaceChildren(message);
  }

  form.addEventListener('submit', function (event) {
    event.preventDefault();
    if (!input.files.length) return;

    button.disabled = true;
    button.textContent = 'Mengunggah dan memvalidasi...';
    result.replaceChildren();

    var formData = new FormData();
    formData.append('file', input.files[0]);

    fetch('/api/upload', { method: 'POST', body: formData })
      .then(function (response) {
        return response.json().then(function (payload) {
          if (!response.ok || !payload.ok) throw new Error(payload.error || 'File tidak dapat divalidasi.');
          return payload;
        });
      })
      .then(function (payload) {
        var summary = payload.summary;
        var message = document.createElement('div');
        message.className = 'alert alert-success';

        var heading = document.createElement('b');
        heading.textContent = 'Dataset berhasil diunggah dan divalidasi.';
        var details = document.createElement('p');
        details.className = 'mb-0 mt-2';
        var distribution = Object.keys(summary.class_distribution).map(function (key) {
          return key + ': ' + summary.class_distribution[key];
        }).join(' · ');
        details.textContent = 'Total sampel: ' + summary.n_samples +
          ' · Distribusi kelas: ' + distribution +
          ' · Nukleotida: ' + summary.unique_nucleotides.join(', ');
        message.append(heading, details);

        var next = document.createElement('a');
        next.href = '/training';
        next.className = 'btn btn-brand w-100 mt-2';
        next.textContent = 'Lanjut ke pelatihan model';
        result.replaceChildren(message, next);
      })
      .catch(function (error) {
        showError(error.message);
        button.disabled = false;
      })
      .finally(function () {
        button.innerHTML = idleLabel;
        if (window.lucide) lucide.createIcons();
      });
  });
})();
