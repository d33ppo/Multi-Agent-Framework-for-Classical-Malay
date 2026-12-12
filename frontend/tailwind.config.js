// Tailwind CSS v3 build for the static frontend, so the page needs no CDN and works offline.
// Rebuild after changing any class name in the files below (Node.js needed only for this step):
//   npx tailwindcss@3.4.19 -c frontend/tailwind.config.js -i frontend/tailwind.input.css -o frontend/vendor/tailwind.css --minify
// tests/test_upload_jobs.py checks that every class the page uses is in the built file.
const path = require('path');

module.exports = {
  content: ['index.html', 'login.html', 'safe_markdown.js', 'error_messages.js'].map(file => path.join(__dirname, file)),
  theme: { extend: {} },
  plugins: [],
};
