(function () {
  var deleteAllButton = document.getElementById('deleteAllBtn');
  var modal = document.getElementById('deleteModal');
  var confirmInput = document.getElementById('confirmInput');
  var confirmButton = document.getElementById('confirmDeleteBtn');
  var cancelButton = document.getElementById('cancelDeleteBtn');

  if (deleteAllButton && modal && confirmInput && confirmButton && cancelButton) {
    function closeModal() {
      modal.style.display = 'none';
      confirmInput.value = '';
      confirmButton.disabled = true;
      confirmButton.textContent = 'Hapus Permanen';
      deleteAllButton.focus();
    }

    deleteAllButton.addEventListener('click', function () {
      modal.style.display = 'flex';
      confirmInput.value = '';
      confirmButton.disabled = true;
      confirmButton.textContent = 'Hapus Permanen';
      window.setTimeout(function () { confirmInput.focus(); }, 50);
    });

    confirmInput.addEventListener('input', function () {
      confirmButton.disabled = confirmInput.value !== 'HAPUS';
    });

    cancelButton.addEventListener('click', closeModal);
    modal.addEventListener('click', function (event) {
      if (event.target === modal) closeModal();
    });
    document.addEventListener('keydown', function (event) {
      if (event.key === 'Escape' && modal.style.display === 'flex') closeModal();
    });

    confirmButton.addEventListener('click', function () {
      confirmButton.disabled = true;
      confirmButton.textContent = 'Menghapus...';

      fetch('/api/history/delete-all', { method: 'POST' })
        .then(function (response) {
          return response.json().then(function (result) {
            if (!response.ok || !result.ok) {
              throw new Error(result.error || 'Riwayat gagal dihapus.');
            }
            return result;
          });
        })
        .then(function (result) {
          closeModal();
          var banner = document.createElement('div');
          banner.className = 'alert alert-success';
          banner.setAttribute('role', 'status');
          banner.textContent = '✅ ' + result.deleted + ' baris riwayat dihapus';
          var content = document.querySelector('.content');
          if (content) content.prepend(banner);
          window.setTimeout(function () { window.location.reload(); }, 1000);
        })
        .catch(function (error) {
          window.alert('Gagal: ' + error.message);
          confirmButton.disabled = confirmInput.value !== 'HAPUS';
          confirmButton.textContent = 'Hapus Permanen';
        });
    });
  }

  document.querySelectorAll('.delete-one-btn').forEach(function (button) {
    button.addEventListener('click', function () {
      if (!window.confirm('Hapus baris riwayat ini?')) return;

      var id = button.dataset.id;
      button.disabled = true;
      fetch('/api/history/delete/' + encodeURIComponent(id), { method: 'POST' })
        .then(function (response) {
          return response.json().then(function (result) {
            if (!response.ok || !result.ok) {
              throw new Error(result.error || 'Baris riwayat gagal dihapus.');
            }
            return result;
          });
        })
        .then(function () {
          var row = button.closest('tr');
          if (!row) return;
          row.style.transition = 'opacity 300ms ease';
          row.style.opacity = '0';
          window.setTimeout(function () { row.remove(); }, 300);
        })
        .catch(function (error) {
          button.disabled = false;
          window.alert('Gagal: ' + error.message);
        });
    });
  });
})();
