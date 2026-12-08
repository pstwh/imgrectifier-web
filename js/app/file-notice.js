if (location.protocol === 'file:') {
  document.querySelector('.engine-dot').dataset.state = 'failed';
  document.getElementById('engine-label').textContent = 'Needs a web server';
  const error = document.getElementById('error');
  error.textContent = 'Browsers do not run this page from a file. Run "npm start" in the project folder, or '
    + '"python -m http.server" for a version without threads, and open the address it prints.';
  error.hidden = false;
  document.getElementById('placeholder').hidden = true;
}
