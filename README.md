# Brain Tumor MRI Classifier: Frontend

React (Vite) website for the ResNet50 brain tumor classifier hosted on a Hugging Face Space.

## Run on your computer

1. Install Node.js (LTS) from https://nodejs.org
2. Open a terminal in this folder and run:

   ```
   npm install
   npm run dev
   ```

3. Open the link it prints (usually http://localhost:5173).

Without a `.env` file the site runs in **demo mode** with example results.

## Connect your model

1. Copy `.env.example` to `.env`.
2. Set `VITE_HF_SPACE` to your Space, e.g. `your-username/brain-tumor-classifier`.
3. Restart `npm run dev`.

The site calls the Space's `/classify` endpoint (defined in the Space's `app.py`).

## Deploy on Vercel

1. Push this folder to a GitHub repository (the `.env` file is not uploaded).
2. On vercel.com: **Add New → Project →** choose the repository. Vercel detects Vite automatically.
3. Under **Environment Variables**, add `VITE_HF_SPACE` = `your-username/brain-tumor-classifier`.
4. Click **Deploy**.

If you change the environment variable later, redeploy so the site picks it up.

Research demonstration only. Not a medical device.
