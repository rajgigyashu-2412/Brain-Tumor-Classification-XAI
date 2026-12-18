# Brain Tumor MRI Classifier: Website

React (Vite) website that runs a ResNet50 brain tumor classifier **in the visitor's browser**
with ONNX Runtime Web. There is no backend server: the image never leaves the user's device,
and hosting is free (website on Vercel, model file in a Hugging Face model repository).

## Run on your computer

1. Install Node.js (LTS) from https://nodejs.org
2. In this folder run:

   ```
   npm install
   npm run dev
   ```

3. Open the link it prints (usually http://localhost:5173).

Without a `.env` file the site runs in **demo mode** with example results.

## Connect your model

1. Upload `brain_tumor_resnet50.onnx` to a free Hugging Face **model** repository.
2. Copy `.env.example` to `.env` and set `VITE_MODEL_URL` to
   `https://huggingface.co/<user>/<repo>/resolve/main/brain_tumor_resnet50.onnx`
3. Restart `npm run dev`.

## Deploy on Vercel

1. Push this folder to GitHub (the `.env` file is not uploaded).
2. On vercel.com: **Add New → Project →** choose the repository.
3. Under **Environment Variables**, add `VITE_MODEL_URL` with the same address.
4. Deploy. If you change the variable later, redeploy.

Research demonstration only. Not a medical device.
