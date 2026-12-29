// An X-ray that was chosen on the front page is checked on the next one. IndexedDB takes it there inside this browser,
// and it's deleted as soon as it has arrived.
function store(work) {
  return new Promise((resolve, reject) => {
    const open = indexedDB.open('thirty-two', 1);
    open.onupgradeneeded = () => open.result.createObjectStore('xray');
    open.onerror = () => reject(open.error);
    open.onsuccess = () => {
      const change = open.result.transaction('xray', 'readwrite');
      const request = work(change.objectStore('xray'));
      change.oncomplete = () => { open.result.close(); resolve(request.result); };
      change.onabort = () => { open.result.close(); reject(change.error); };
    };
  });
}

export const forget = () => store((xray) => xray.clear());

export async function give(file) {                  // its bytes, because some browsers do not keep the file itself
  const next = { name: file.name, type: file.type, bytes: await file.arrayBuffer() };
  await store((xray) => xray.put(next, 'next'));
}

export async function take(use) {
  const next = await store((xray) => xray.get('next'));
  if (!next) return;
  use(new File([next.bytes], next.name, { type: next.type }));
  await forget();
}
