# Running FacePrint on Termux

Running a full AI pipeline on Termux is possible but requires a Linux environment (proot-distro) due to complex dependencies like `onnxruntime`, `opencv`, and `faiss`.

## 1. Set up Ubuntu on Termux

First, install `proot-distro` and set up an Ubuntu environment:

```bash
pkg update && pkg upgrade
pkg install proot-distro
proot-distro install ubuntu
proot-distro login ubuntu
```

## 2. Install System Dependencies (inside Ubuntu)

Once inside the Ubuntu shell, install the necessary libraries:

```bash
apt update && apt upgrade
apt install -y python3 python3-pip python3-venv git build-essential cmake libglib2.0-0 libsm6 libxrender1 libxext6 libgl1-mesa-glx libgomp1 wget nodejs npm
```

## 3. Clone and Set Up Backend

```bash
git clone https://github.com/your-username/faceprint.git
cd faceprint/backend

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install requirements
pip install --upgrade pip
pip install -r requirements.txt
```

### Configure for CPU
Edit your `.env` file to ensure the AI models run on the CPU (Termux does not support CUDA):

```bash
cp .env.example .env
sed -i 's/INSIGHTFACE_CTX=0/INSIGHTFACE_CTX=-1/' .env
```

## 4. Run the Backend

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

## 5. Set Up and Run Frontend (new terminal)

Open a new Termux session, login to ubuntu (`proot-distro login ubuntu`), and navigate to the project:

```bash
cd faceprint/frontend
npm install
npm run dev
```

Visit: `http://localhost:3000` in your Android browser.

---

### Troubleshooting on Termux

- **Out of Memory:** AI models require significant RAM. Close other apps.
- **Slow Inference:** Running deep learning models on mobile CPUs will take 5–15 seconds per analysis.
- **Port Access:** If you can't access `localhost:3000`, try your internal IP (e.g., `192.168.x.x:3000`).

### Common Error: `Undefined variable android_ndk_path`
If you see errors related to `android_ndk_path` or `better-sqlite3` failing to install, it means you are likely running `npm install` **directly in Termux** instead of inside the **Ubuntu proot environment**.

**Fix:**
1. Ensure you have logged into Ubuntu: `proot-distro login ubuntu`
2. Navigate to the project folder *inside* Ubuntu.
3. Run `npm install` there. The Ubuntu environment provides a standard Linux userspace that avoids most Termux-specific native compilation issues.
