using System;
using System.IO;
using System.Diagnostics;
using System.Windows.Forms;
class Launcher {
    [STAThread] static void Main() {
        var root = AppDomain.CurrentDomain.BaseDirectory;
        string py = Path.Combine(root, @"runtime\pythonw.exe");
        try {
            if (!File.Exists(py) || !File.Exists(Path.Combine(root,"studio.py")))
                throw new Exception("Extrae todo el ZIP antes de abrir Colab Bridge.");
            Process.Start(new ProcessStartInfo(py, "-B studio.py") {
                WorkingDirectory = root, UseShellExecute = false, CreateNoWindow = true
            });
        } catch(Exception e) { MessageBox.Show(e.Message,"Colab Bridge"); }
    }
}
