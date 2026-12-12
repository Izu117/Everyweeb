using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.Net;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Windows.Forms;

namespace EveryweebTrayApp
{
    internal sealed class WinJobObject : IDisposable
    {
        private IntPtr _handle;

        [StructLayout(LayoutKind.Sequential)]
        private struct IO_COUNTERS
        {
            public ulong ReadOperationCount;
            public ulong WriteOperationCount;
            public ulong OtherOperationCount;
            public ulong ReadTransferCount;
            public ulong WriteTransferCount;
            public ulong OtherTransferCount;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct JOBOBJECT_BASIC_LIMIT_INFORMATION
        {
            public long PerProcessUserTimeLimit;
            public long PerJobUserTimeLimit;
            public uint LimitFlags;
            public UIntPtr MinimumWorkingSetSize;
            public UIntPtr MaximumWorkingSetSize;
            public uint ActiveProcessLimit;
            public UIntPtr Affinity;
            public uint PriorityClass;
            public uint SchedulingClass;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct JOBOBJECT_EXTENDED_LIMIT_INFORMATION
        {
            public JOBOBJECT_BASIC_LIMIT_INFORMATION BasicLimitInformation;
            public IO_COUNTERS IoInfo;
            public UIntPtr ProcessMemoryLimit;
            public UIntPtr JobMemoryLimit;
            public UIntPtr PeakProcessMemoryUsed;
            public UIntPtr PeakJobMemoryUsed;
        }

        [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        private static extern IntPtr CreateJobObject(IntPtr lpJobAttributes, string lpName);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool SetInformationJobObject(
            IntPtr hJob, int infoType, IntPtr lpJobObjectInfo, uint cbJobObjectInfoLength);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool CloseHandle(IntPtr hObject);

        private static Exception Failure(string operation)
        {
            int code = Marshal.GetLastWin32Error();
            return new InvalidOperationException(operation + " failed (Win32 " + code + "): "
                + new System.ComponentModel.Win32Exception(code).Message);
        }

        public WinJobObject()
        {
            _handle = CreateJobObject(IntPtr.Zero, null);
            if (_handle == IntPtr.Zero) throw Failure("CreateJobObject");

            var info = new JOBOBJECT_EXTENDED_LIMIT_INFORMATION();
            info.BasicLimitInformation.LimitFlags = 0x2000; // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            int length = Marshal.SizeOf(typeof(JOBOBJECT_EXTENDED_LIMIT_INFORMATION));
            IntPtr ptr = Marshal.AllocHGlobal(length);
            try
            {
                Marshal.StructureToPtr(info, ptr, false);
                if (!SetInformationJobObject(_handle, 9, ptr, (uint)length))
                    throw Failure("SetInformationJobObject");
            }
            catch
            {
                Dispose();
                throw;
            }
            finally
            {
                Marshal.FreeHGlobal(ptr);
            }
        }

        public void Assign(Process proc)
        {
            if (!AssignProcessToJobObject(_handle, proc.Handle))
                throw Failure("AssignProcessToJobObject");
        }

        public void Dispose()
        {
            if (_handle != IntPtr.Zero)
            {
                CloseHandle(_handle);
                _handle = IntPtr.Zero;
            }
        }
    }

    internal sealed class LogViewerForm : Form
    {
        private readonly TextBox _box;

        public LogViewerForm(Func<string> getLogs)
        {
            Text = "Everyweeb — Local Server Logs";
            Size = new Size(760, 440);
            StartPosition = FormStartPosition.CenterScreen;
            BackColor = Color.FromArgb(13, 22, 32);
            ForeColor = Color.FromArgb(241, 245, 249);
            Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);

            _box = new TextBox
            {
                Multiline = true,
                ReadOnly = true,
                ScrollBars = ScrollBars.Both,
                WordWrap = false,
                Dock = DockStyle.Fill,
                BackColor = Color.FromArgb(13, 22, 32),
                ForeColor = Color.FromArgb(226, 232, 240),
                Font = new Font("Consolas", 9.5f),
                BorderStyle = BorderStyle.None
            };
            Controls.Add(_box);

            var timer = new System.Windows.Forms.Timer { Interval = 1000 };
            Action refresh = () =>
            {
                string next = getLogs();
                if (_box.Text != next)
                {
                    _box.Text = next;
                    _box.SelectionStart = _box.TextLength;
                    _box.ScrollToCaret();
                }
            };
            timer.Tick += (s, e) => refresh();
            FormClosed += (s, e) => { timer.Stop(); timer.Dispose(); };
            refresh();
            timer.Start();
        }
    }

    internal sealed class TrayContext : ApplicationContext
    {
        private const string ServerUrl = "http://127.0.0.1:8765";
        private readonly string _rootDir;
        private readonly NotifyIcon _tray;
        private readonly ToolStripMenuItem _statusItem;
        private readonly ToolStripMenuItem _toggleItem;
        private readonly System.Windows.Forms.Timer _pollTimer;
        private readonly Queue<string> _logRing = new Queue<string>(320);
        private readonly object _logLock = new object();

        private enum ServerState { Offline, Starting, OwnedRunning, AttachedRunning, Stopping, Failed }
        private ServerState _state;
        private readonly ToolStripMenuItem _restartItem;
        private WinJobObject _job;
        private Process _serverProc;
        private LogViewerForm _logForm;
        private bool _isReady;
        private bool _balloonShown;

        public TrayContext(string rootDir)
        {
            _rootDir = rootDir;
            _statusItem = new ToolStripMenuItem("Everyweeb — Starting...") { Enabled = false };
            var openDash = new ToolStripMenuItem("Open Web Dashboard (127.0.0.1:8765)", null, (s, e) => OpenUrl(ServerUrl));
            openDash.Font = new Font(openDash.Font, FontStyle.Bold);
            _toggleItem = new ToolStripMenuItem("Stop Local Server", null, (s, e) => ToggleServer());
            _restartItem = new ToolStripMenuItem("Restart Local Server", null, (s, e) => RestartServer());
            var logsItem = new ToolStripMenuItem("View Server Logs...", null, (s, e) => ShowLogs());
            var extItem = new ToolStripMenuItem("Open Extension Folder", null, (s, e) => OpenFolder(Path.Combine(_rootDir, "extension")));
            var exitItem = new ToolStripMenuItem("Exit Everyweeb", null, (s, e) => ExitApp());

            var menu = new ContextMenuStrip();
            menu.Items.AddRange(new ToolStripItem[]
            {
                _statusItem,
                new ToolStripSeparator(),
                openDash,
                _toggleItem,
                _restartItem,
                logsItem,
                new ToolStripSeparator(),
                extItem,
                new ToolStripSeparator(),
                exitItem
            });

            _tray = new NotifyIcon
            {
                Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath) ?? SystemIcons.Application,
                Text = "Everyweeb — Local Manga Translator",
                ContextMenuStrip = menu,
                Visible = true
            };
            _tray.DoubleClick += (s, e) => OpenUrl(ServerUrl);

            _pollTimer = new System.Windows.Forms.Timer { Interval = 3500 };
            _pollTimer.Tick += (s, e) => PollHealthAsync();
            _pollTimer.Start();

            EnsureServerRunning();
        }

        private void AppendLog(string line)
        {
            if (string.IsNullOrEmpty(line)) return;
            lock (_logLock)
            {
                if (_logRing.Count >= 300) _logRing.Dequeue();
                _logRing.Enqueue(line);
            }
        }

        private string GetLogs()
        {
            lock (_logLock)
            {
                return string.Join(Environment.NewLine, _logRing.ToArray());
            }
        }

        private bool IsEndpointUp(out string body)
        {
            body = null;
            try
            {
                var req = (HttpWebRequest)WebRequest.Create(ServerUrl + "/health");
                req.Method = "GET";
                req.Timeout = 1200;
                req.ReadWriteTimeout = 1200;
                req.Proxy = null;
                using (var resp = (HttpWebResponse)req.GetResponse())
                using (var reader = new StreamReader(resp.GetResponseStream(), Encoding.UTF8))
                {
                    body = reader.ReadToEnd();
                    return resp.StatusCode == HttpStatusCode.OK;
                }
            }
            catch
            {
                return false;
            }
        }

        private void SetState(ServerState state)
        {
            _state = state;
            bool attached = state == ServerState.AttachedRunning;
            bool owned = state == ServerState.Starting || state == ServerState.OwnedRunning;
            _toggleItem.Enabled = _restartItem.Enabled = !attached && state != ServerState.Stopping;
            _toggleItem.Text = attached ? "Attached (read-only)" : owned ? "Stop Local Server" : "Start Local Server";
        }

        private void EnsureServerRunning()
        {
            string existing;
            if (IsEndpointUp(out existing))
            {
                AppendLog("[tray] Attached to running Everyweeb server on " + ServerUrl);
                UpdateStatusFromHealth(existing);
                return;
            }
            StartServer();
        }

        private void StartServer()
        {
            if (_state == ServerState.AttachedRunning) return;
            StopServer();
            string pythonExe = Path.Combine(_rootDir, ".venv", "Scripts", "python.exe");
            if (!File.Exists(pythonExe))
            {
                _statusItem.Text = "Everyweeb — Setup required";
                _toggleItem.Text = "Run Installer (Install.bat)";
                var answer = MessageBox.Show(
                    "Everyweeb runtime is not installed yet.\n\nRun Install.bat now to automatically download portable Python, GPU backend, and verified models?",
                    "Everyweeb Setup",
                    MessageBoxButtons.YesNo,
                    MessageBoxIcon.Information);
                if (answer == DialogResult.Yes)
                {
                    string bat = Path.Combine(_rootDir, "Install.bat");
                    if (File.Exists(bat))
                    {
                        Process.Start(new ProcessStartInfo(bat) { WorkingDirectory = _rootDir, UseShellExecute = true });
                    }
                }
                return;
            }

            try
            {
                var psi = new ProcessStartInfo
                {
                    FileName = pythonExe,
                    Arguments = "-X utf8 -u -m app.server --preload-models",
                    WorkingDirectory = _rootDir,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true,
                    StandardOutputEncoding = Encoding.UTF8,
                    StandardErrorEncoding = Encoding.UTF8
                };
                psi.EnvironmentVariables["PYTHONNOUSERSITE"] = "1";
                psi.EnvironmentVariables["PYTHONDONTWRITEBYTECODE"] = "1";

                var proc = new Process { StartInfo = psi, EnableRaisingEvents = true };
                proc.OutputDataReceived += (s, e) => AppendLog(e.Data);
                proc.ErrorDataReceived += (s, e) => AppendLog(e.Data);
                proc.Exited += (s, e) =>
                {
                    try { AppendLog("[tray] Server process exited (" + proc.ExitCode + ")."); }
                    catch (InvalidOperationException) { AppendLog("[tray] Server process closed."); }
                };

                proc.Start();
                _serverProc = proc;
                try
                {
                    _job = new WinJobObject();
                    _job.Assign(proc);
                }
                catch (Exception error)
                {
                    if (_job != null) _job.Dispose();
                    _job = null;
                    AppendLog("[tray] " + error.Message + " Using taskkill /T on shutdown. Check process permissions.");
                }
                proc.BeginOutputReadLine();
                proc.BeginErrorReadLine();
                SetState(ServerState.Starting);
                _statusItem.Text = "Everyweeb — Loading GPU models...";
                AppendLog("[tray] Started hidden local server (PID " + proc.Id + ").");
            }
            catch (Exception ex)
            {
                StopServer();
                SetState(ServerState.Failed);
                AppendLog("[tray] Failed to start server: " + ex.Message);
                _statusItem.Text = "Everyweeb — Start failed";
            }
        }

        private void KillOwnedTree(Process proc)
        {
            try
            {
                var psi = new ProcessStartInfo(Path.Combine(Environment.SystemDirectory, "taskkill.exe"),
                    "/F /T /PID " + proc.Id) { UseShellExecute = false, CreateNoWindow = true };
                using (var killer = Process.Start(psi))
                {
                    if (!killer.WaitForExit(5000) || killer.ExitCode != 0)
                        AppendLog("[tray] taskkill /T failed or timed out. Check for remaining child processes.");
                }
            }
            catch (Exception error)
            {
                AppendLog("[tray] Process tree cleanup failed: " + error.Message);
            }
            if (!proc.HasExited) proc.Kill();
        }

        private void StopServer()
        {
            SetState(ServerState.Stopping);
            try
            {
                if (_serverProc != null && !_serverProc.HasExited)
                {
                    if (_job == null) KillOwnedTree(_serverProc);
                    else _job.Dispose();
                    _serverProc.WaitForExit(3000);
                }
            }
            catch (Exception error) { AppendLog("[tray] Stop failed: " + error.Message); }
            finally
            {
                SetState(ServerState.Offline);
                if (_serverProc != null) { _serverProc.Dispose(); _serverProc = null; }
                if (_job != null) { _job.Dispose(); _job = null; }
                _isReady = false;
            }
        }

        private void ToggleServer()
        {
            if (_state == ServerState.AttachedRunning) return;
            if (_serverProc != null && !_serverProc.HasExited)
            {
                StopServer();
                _statusItem.Text = "Everyweeb — Stopped";
                AppendLog("[tray] Server stopped by user.");
            }
            else
            {
                EnsureServerRunning();
            }
        }

        private void RestartServer()
        {
            if (_state == ServerState.AttachedRunning) return;
            AppendLog("[tray] Restarting local server...");
            if (_serverProc != null && !_serverProc.HasExited) StartServer();
            else EnsureServerRunning();
        }

        private void PollHealthAsync()
        {
            ThreadPool.QueueUserWorkItem(_ =>
            {
                string body;
                bool up = IsEndpointUp(out body);
                try
                {
                    if (_tray != null && _tray.ContextMenuStrip != null && !_tray.ContextMenuStrip.IsDisposed)
                    {
                        _tray.ContextMenuStrip.BeginInvoke((Action)(() =>
                        {
                            if (up) UpdateStatusFromHealth(body);
                            else
                            {
                                bool running = _serverProc != null && !_serverProc.HasExited;
                                _statusItem.Text = running ? "Everyweeb — Loading GPU models..." : "Everyweeb — Offline";
                                SetState(running ? ServerState.Starting : ServerState.Offline);
                                _tray.Text = "Everyweeb — " + (running ? "Loading..." : "Offline");
                            }
                        }));
                    }
                }
                catch { }
            });
        }

        private void UpdateStatusFromHealth(string json)
        {
            bool ready = json != null && json.IndexOf("\"ready\": true", StringComparison.OrdinalIgnoreCase) >= 0
                || (json != null && json.IndexOf("\"ready\":true", StringComparison.OrdinalIgnoreCase) >= 0);
            int used = ExtractInt(json, "vram_used_mb");
            int total = ExtractInt(json, "vram_total_mb");

            string vram = total > 0
                ? string.Format(" · {0:0.0}/{1:0.0} GB VRAM", used / 1024.0, total / 1024.0)
                : "";
            string state = ready ? "Connected" : "Loading models";
            _statusItem.Text = "Everyweeb — " + state + vram;
            SetState(_serverProc != null && !_serverProc.HasExited
                ? ServerState.OwnedRunning : ServerState.AttachedRunning);
            string tip = "Everyweeb (" + state + vram + ")";
            _tray.Text = tip.Length > 63 ? tip.Substring(0, 63) : tip;

            if (ready && !_isReady && !_balloonShown)
            {
                _balloonShown = true;
                _tray.ShowBalloonTip(
                    3000,
                    "Everyweeb is ready",
                    "Local GPU server is live at 127.0.0.1:8765. Double-click the tray icon to open the Dashboard.",
                    ToolTipIcon.Info);
            }
            _isReady = ready;
        }

        private static int ExtractInt(string json, string key)
        {
            if (string.IsNullOrEmpty(json)) return 0;
            var m = Regex.Match(json, "\"" + key + "\"\\s*:\\s*(\\d+)");
            int val;
            return m.Success && int.TryParse(m.Groups[1].Value, out val) ? val : 0;
        }

        private void ShowLogs()
        {
            if (_logForm == null || _logForm.IsDisposed)
            {
                _logForm = new LogViewerForm(GetLogs);
            }
            _logForm.Show();
            _logForm.BringToFront();
        }

        private static void OpenUrl(string url)
        {
            try { Process.Start(new ProcessStartInfo(url) { UseShellExecute = true }); }
            catch { }
        }

        private static void OpenFolder(string path)
        {
            try
            {
                if (Directory.Exists(path))
                    Process.Start(new ProcessStartInfo("explorer.exe", "\"" + path + "\"") { UseShellExecute = true });
            }
            catch { }
        }

        private void ExitApp()
        {
            _pollTimer.Stop();
            _pollTimer.Dispose();
            StopServer();
            _tray.Visible = false;
            _tray.Dispose();
            if (_logForm != null && !_logForm.IsDisposed) _logForm.Close();
            ExitThread();
        }
    }

    internal static class Program
    {
        [STAThread]
        private static void Main()
        {
            bool createdNew;
            using (var mutex = new Mutex(true, "Local\\EveryweebTrayMutex", out createdNew))
            {
                if (!createdNew)
                {
                    try { Process.Start(new ProcessStartInfo("http://127.0.0.1:8765") { UseShellExecute = true }); }
                    catch { }
                    return;
                }
                Application.EnableVisualStyles();
                Application.SetCompatibleTextRenderingDefault(false);
                string rootDir = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\');
                Application.Run(new TrayContext(rootDir));
            }
        }
    }
}
