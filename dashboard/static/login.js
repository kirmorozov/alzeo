document.getElementById('f').addEventListener('submit', async ev => {
  ev.preventDefault();
  const e = document.getElementById('e');
  e.textContent = '';
  try {
    const r = await fetch('/api/login', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({key: document.getElementById('k').value.trim()})
    });
    // to the view the address named (#agent); on / itself that address is this very page, read again
    if (r.ok) { if (location.pathname === '/') location.reload(); else location.href = '/' + location.hash; return; }
    e.textContent = r.status === 429 ? 'Too many attempts, wait a minute.'
                  : r.status === 403 ? 'Wrong key.'
                  : 'Login failed (' + r.status + ').';
  } catch { e.textContent = 'Cockpit unreachable.'; }
});
