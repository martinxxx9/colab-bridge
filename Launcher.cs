using System;
using System.IO;
using System.Diagnostics;
using System.Windows.Forms;
class Launcher {
    [STAThread] static void Main() {
        var root = AppDomain.CurrentDomain.BaseDirectory;
        string py = Path.Combine(root, @"runtime\pythonw.exe");
        bool smoke = Environment.GetEnvironmentVariable("COLAB_BRIDGE_SMOKE") == "1";
        try {
            if (!File.Exists(py) || !File.Exists(Path.Combine(root,"studio.py")))
                throw new Exception("Extrae todo el ZIP antes de abrir Colab Bridge.");
            string args = smoke
                ? "-B -c \"import studio, colab_t3; assert colab_t3.PORTABLE\""
                : "-B studio.py";
            var proc = Process.Start(new ProcessStartInfo(py, args) {
                WorkingDirectory = root, UseShellExecute = false, CreateNoWindow = true
            });
            if (smoke) {
                if (proc == null || !proc.WaitForExit(120000))
                    Environment.Exit(2);
                Environment.Exit(proc.ExitCode);
            }
        } catch(Exception e) {
            if (smoke) Environment.Exit(3);
            MessageBox.Show(e.Message,"Colab Bridge");
        }
    }
}
