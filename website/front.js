// The front page: an X-ray that is chosen or dropped here is checked on the next page.
import { forget, give } from './browser/handover.js';

const $ = (id) => document.getElementById(id);

async function check(file) {
  if (!file) return;
  const problem = file.size > 20 * 1024 * 1024 ? 'The file is larger than 20 MB.' : /^image\/(jpeg|png)$/.test(file.type) ? '' : 'Use a JPEG or PNG file.';
  $('problem').textContent = problem;
  $('problem').hidden = !problem;
  if (problem) return;
  try { await give(file); } catch { /* this browser keeps nothing, so the next page asks again */ }
  location.href = 'check.html';
}

$('choose').addEventListener('click', () => $('file').click());
$('file').addEventListener('change', () => { const [file] = $('file').files; $('file').value = ''; check(file); });
addEventListener('dragover', (e) => { e.preventDefault(); document.body.classList.add('over'); });
addEventListener('dragleave', (e) => { if (!e.relatedTarget) document.body.classList.remove('over'); });
addEventListener('drop', (e) => { e.preventDefault(); document.body.classList.remove('over'); check(e.dataTransfer.files[0]); });
forget().catch(() => {});                                            // one that never arrived
navigator.serviceWorker?.register('sw.js').catch(() => {});          // the next page is faster with it, see browser/page.js
