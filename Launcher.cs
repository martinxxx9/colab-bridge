using System;
using System.IO;
using System.Diagnostics;
using System.Text;
using System.Windows.Forms;

class Launcher {
    static readonly object LogLock = new object();
    static string logPath;
    static StreamWriter logWriter;
    const int StartupGraceMs = 8000;
    const long MaxLogBytes = 1024 * 1024;

    static string SetupLog() {
        string dir = null;
        try {
            string local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            if (!string.IsNullOrEmpty(local))
                dir = Path.Combine(local, "ColabBridge\\logs");
        } catch (Exception) { }
        if (string.IsNullOrEmpty(dir)) {
            try { dir = Path.Combine(Path.GetTempPath(), "ColabBridge-logs"); }
            catch (Exception) { dir = null; }
        }
        if (string.IsNullOrEmpty(dir)) return null;
        try {
            Directory.CreateDirectory(dir);
            string path = Path.Combine(dir, "launcher.log");
            try {
                FileInfo info = new FileInfo(path);
                if (info.Exists && info.Length > MaxLogBytes) {
                    string old = path + ".1";
                    if (File.Exists(old)) File.Delete(old);
                    File.Move(path, old);
                }
            } catch (Exception) { }
            logWriter = new StreamWriter(new FileStream(path, FileMode.Append, FileAccess.Write, FileShare.ReadWrite), new UTF8Encoding(false));
            logWriter.AutoFlush = true;
            return path;
        } catch (Exception) {
            return null;
        }
    }

    static void WriteLog(string text) {
        if (string.IsNullOrEmpty(text)) return;
        lock (LogLock) {
            if (logWriter == null) return;
            try {
                logWriter.WriteLine(DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss") + " " + text);
            } catch (Exception) { }
        }
    }

    static void CloseLog() {
        lock (LogLock) {
            if (logWriter != null) {
                try { logWriter.Flush(); logWriter.Dispose(); } catch (Exception) { }
                logWriter = null;
            }
        }
    }

    static string TailLog(string path) {
        if (string.IsNullOrEmpty(path)) return "";
        try {
            using (FileStream stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite)) {
                long length = stream.Length;
                long start = Math.Max(0, length - 2000);
                stream.Seek(start, SeekOrigin.Begin);
                byte[] buffer = new byte[length - start];
                int read = stream.Read(buffer, 0, buffer.Length);
                if (read <= 0) return "";
                string text = Encoding.UTF8.GetString(buffer, 0, read).Trim();
                return text.Length > 1200 ? text.Substring(text.Length - 1200) : text;
            }
        } catch (Exception) {
            return "";
        }
    }

    static bool HasInteractiveDesktop() {
        try {
            return Environment.UserInteractive && Process.GetCurrentProcess().SessionId != 0;
        } catch (Exception) {
            return false;
        }
    }

    static void ShowError(string message, bool includeLog) {
        string full = message;
        if (includeLog && !string.IsNullOrEmpty(logPath)) {
            full += "\n\nRegistro: " + logPath;
            string tail = TailLog(logPath);
            if (!string.IsNullOrEmpty(tail)) full += "\n\n" + tail;
        }
        if (!HasInteractiveDesktop()) {
            WriteLog("ERROR: " + full.Replace("\r", " ").Replace("\n", " | "));
            return;
        }
        try {
            MessageBox.Show(full, "Colab Bridge", MessageBoxButtons.OK, MessageBoxIcon.Error);
        } catch (Exception) {
            WriteLog("ERROR (MessageBox fallo): " + full.Replace("\r", " ").Replace("\n", " | "));
        }
    }

    [STAThread]
    static int Main() {
        string root = AppDomain.CurrentDomain.BaseDirectory;
        string py = Path.Combine(root, @"runtime\pythonw.exe");
        bool smoke = Environment.GetEnvironmentVariable("COLAB_BRIDGE_SMOKE") == "1";
        try {
            if (!File.Exists(py) || !File.Exists(Path.Combine(root, "studio.py"))) {
                if (smoke) return 1;
                ShowError("Extrae todo el ZIP antes de abrir Colab Bridge.", false);
                return 1;
            }
            if (smoke) {
                // Modo de verificacion del ZIP: arranca python y propaga su codigo.
                string smokeArgs = "-B -c \"import studio, colab_t3; assert colab_t3.PORTABLE\"";
                var smokeProc = Process.Start(new ProcessStartInfo(py, smokeArgs) {
                    WorkingDirectory = root, UseShellExecute = false, CreateNoWindow = true
                });
                if (smokeProc == null || !smokeProc.WaitForExit(120000))
                    return 2;
                return smokeProc.ExitCode;
            }
            logPath = SetupLog();
            WriteLog("Iniciando Colab Bridge desde " + root);
            ProcessStartInfo info = new ProcessStartInfo(py, "-B studio.py");
            info.WorkingDirectory = root;
            info.UseShellExecute = false;
            info.CreateNoWindow = true;
            info.RedirectStandardOutput = true;
            info.RedirectStandardError = true;
            Process child = new Process();
            child.StartInfo = info;
            child.OutputDataReceived += delegate(object sender, DataReceivedEventArgs args) {
                if (args.Data != null) WriteLog("[out] " + args.Data);
            };
            child.ErrorDataReceived += delegate(object sender, DataReceivedEventArgs args) {
                if (args.Data != null) WriteLog("[err] " + args.Data);
            };
            if (!child.Start()) {
                WriteLog("Process.Start devolvio false");
                ShowError("No se pudo iniciar Colab Bridge.", true);
                return 1;
            }
            child.BeginOutputReadLine();
            child.BeginErrorReadLine();
            bool exitedEarly = child.WaitForExit(StartupGraceMs);
            if (exitedEarly) {
                child.WaitForExit();
                int earlyCode = child.ExitCode;
                WriteLog("Salida prematura con codigo " + earlyCode);
                if (earlyCode != 0) {
                    ShowError("Colab Bridge se cerro durante el arranque (codigo " + earlyCode + ").", true);
                    return earlyCode;
                }
                return 0;
            }
            // El hijo sigue vivo tras la gracia: el lanzador no queda residente
            // toda la sesion (evita proceso duplicado y bloqueo de limpieza de
            // versiones antiguas). Los fallos de arranque ya quedaron registrados.
            WriteLog("Colab Bridge sigue en ejecucion (PID " + child.Id + "); el lanzador termina.");
            try { child.CancelOutputRead(); } catch (Exception) { }
            try { child.CancelErrorRead(); } catch (Exception) { }
            return 0;
        } catch (Exception error) {
            if (smoke) return 3;
            WriteLog("Error del lanzador: " + error.ToString());
            ShowError(error.Message, true);
            return 1;
        } finally {
            CloseLog();
        }
    }
}
