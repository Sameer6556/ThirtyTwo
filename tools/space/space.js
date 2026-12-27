// The page on a free Hugging Face Space: Full mode goes to the Gradio endpoint of app.py, because only that one gets a
// GPU. Gradio's client also passes on who is asking, since Hugging Face counts the GPU time per visitor.
import { Client } from './gradio-client.js';

const quick = window.send;
let client = null;

function connect() {
  client ??= Client.connect(window.location.origin, { record_history: false }).catch((e) => {
    client = null;                           // try again with the next X-ray
    throw e;
  });
  return client;
}

function base64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.slice(reader.result.indexOf(',') + 1));
    reader.onerror = () => reject(new Error('Could not read the file.'));
    reader.readAsDataURL(file);
  });
}

window.send = async (image, name, mode) => {
  if (mode !== 'full') return quick(image, name, mode);
  try {
    const app = await connect();
    const answer = await app.predict('/full', { image: await base64(image) });
    return answer.data[0];
  } catch (e) {
    throw new Error(String(e?.message || '').replace(/<[^>]*>/g, ''));      // some messages contain links
  }
};

connect().catch(() => {});
