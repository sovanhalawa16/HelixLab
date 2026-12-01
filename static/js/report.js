(function () {
  var printButton = document.getElementById('printReportBtn');
  if (printButton) {
    printButton.addEventListener('click', function () {
      window.print();
    });
  }
})();
