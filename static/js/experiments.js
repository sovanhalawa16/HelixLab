(function () {
  // Aktifkan
  document.querySelectorAll('.activate-btn').forEach(function (btn) {
    btn.addEventListener('click', function () {
      var id = btn.dataset.id;
      btn.disabled = true;
      btn.textContent = '...';
      fetch('/api/experiments/' + id + '/activate', { method: 'POST' })
        .then(function (r) { return r.json(); })
        .then(function (j) {
          if (!j.ok) throw new Error(j.error);
          location.reload();
        })
        .catch(function (e) {
          alert('Gagal: ' + e.message);
          btn.disabled = false;
          btn.textContent = 'Aktifkan';
        });
    });
  });

  // Hapus
  document.querySelectorAll('.delete-btn').forEach(function (btn) {
    btn.addEventListener('click', function () {
      var id = btn.dataset.id;
      if (!confirm('Hapus Run #' + id + '? File model akan terhapus permanen.')) return;
      fetch('/api/experiments/' + id + '/delete', { method: 'POST' })
        .then(function (r) { return r.json(); })
        .then(function (j) {
          if (!j.ok) throw new Error(j.error);
          var row = document.querySelector('tr[data-id="' + id + '"]');
          if (row) {
            row.style.transition = 'opacity .3s';
            row.style.opacity = '0';
            setTimeout(function () { location.reload(); }, 300);
          }
        })
        .catch(function (e) { alert('Gagal: ' + e.message); });
    });
  });

  // Rename
  document.querySelectorAll('.rename-btn').forEach(function (btn) {
    btn.addEventListener('click', function () {
      var id = btn.dataset.id;
      var span = document.querySelector('.exp-name[data-id="' + id + '"]');
      var current = span ? span.textContent : '';
      var newName = prompt('Nama baru:', current);
      if (newName === null) return;
      newName = newName.trim();
      if (!newName || newName === current) return;

      fetch('/api/experiments/' + id + '/rename', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: newName })
      })
        .then(function (r) { return r.json(); })
        .then(function (j) {
          if (!j.ok) throw new Error(j.error);
          if (span) span.textContent = j.name;
        })
        .catch(function (e) { alert('Gagal: ' + e.message); });
    });
  });
})();