using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using UnityEngine;
using UnityEngine.Events;

/// <summary>
/// Lima state arah kepala. Nama enum dipertahankan (EyeState) supaya skrip lain yang sudah memakainya
/// tidak perlu diubah; sekarang artinya arah KEPALA.
/// </summary>
public enum EyeState { Neutral, Left, Right, Up, Down }

/// <summary>Slot aksi wajah di luar lima arah kepala. Urutan dan nama sama dengan config.py (ACTIONS).</summary>
public enum FaceAction { MouthOpen, Blink, BrowRaise, Smile, WinkLeft, WinkRight }

/// <summary>
/// PlayerInputHandler versi MediaPipe penuh: input dari paket UDP skrip Python (run_control.py).
///
/// KONTROL UTAMA = gerakan kepala (tidak berubah dari versi sebelumnya):
///   Left -> jalan kiri | Right -> jalan kanan | Up -> lompat (tahan = lompat tinggi)
///   Down -> serang | Neutral -> diam
/// API untuk PlayerMovement tetap: MovementVector, IsMoving, JumpPressed/Released, AttackPressed/Released.
///
/// TAMBAHAN = aksi wajah (mulut terbuka, kedip lama, angkat alis, senyum, wink kiri/kanan):
///   - event ActionPressed(FaceAction) / ActionReleased(FaceAction)
///   - IsActionHeld(FaceAction)
///   - atau sambungkan langsung di Inspector lewat daftar "Bindings" (UnityEvent), tanpa kode.
/// Aksi dikirim sebagai pencacah (n) yang hanya naik; Pressed dipicu saat n bertambah, sehingga satu paket UDP
/// yang hilang tidak membuat pemicu terlewat.
///
/// Pasang di GameObject pemain (sama dengan PlayerMovement). File ini MENGGANTIKAN PlayerInputHandler lama.
/// </summary>
[DisallowMultipleComponent]
public class PlayerInputHandler_MP : MonoBehaviour
{
    // ---------------- API untuk PlayerMovement dan skrip lain ----------------
    public event Action JumpPressed;
    public event Action JumpReleased;
    public event Action AttackPressed;
    public event Action AttackReleased;

    /// <summary>Aksi wajah mulai aktif (setelah lolos waktu-tahan minimal di Python).</summary>
    public event Action<FaceAction> ActionPressed;
    /// <summary>Aksi wajah dilepas.</summary>
    public event Action<FaceAction> ActionReleased;

    public Vector2 MovementVector { get; private set; }
    public bool IsMoving { get { return Mathf.Abs(MovementVector.x) > 0.01f; } }
    public EyeState State { get { return _state; } }

    public bool IsActionHeld(FaceAction a) { return _actHeld[(int)a]; }

    /// <summary>Matikan sementara (cutscene, menu). State dikembalikan ke Neutral dan semua aksi dilepas.</summary>
    public bool InputEnabled
    {
        get { return _inputEnabled; }
        set { _inputEnabled = value; if (!value) ForceNeutral(); }
    }

    // ---------------- Pengaturan (Inspector) ----------------
    [Header("Jaringan")]
    [SerializeField] private int port = 5005;
    [SerializeField] private float maxAgeMs = 250f;          // tanpa paket baru selama ini -> Neutral + aksi dilepas

    [Header("Penstabil (FSM)")]
    [Tooltip("Python sudah melakukan debounce, jadi 1 cukup. Naikkan hanya jika masih terlalu sensitif.")]
    [SerializeField] private float minConf = 0.6f;
    [SerializeField] private int enterFrames = 1;            // paket berturut-turut agar pindah ke Left/Right/Up/Down
    [SerializeField] private int releaseFrames = 1;          // paket berturut-turut agar kembali ke Neutral
    [SerializeField] private float jumpCooldownS = 0.15f;    // jeda minimum antar JumpPressed
    [SerializeField] private float attackCooldownS = 0.30f;  // jeda minimum antar AttackPressed

    [Header("Lompat sambil bergerak")]
    [Tooltip("Kepala hanya punya satu arah pada satu waktu. Jika aktif, arah jalan sebelum mendongak " +
             "dipertahankan selama Up.")]
    [SerializeField] private bool carryDirectionIntoJump = true;
    [SerializeField] private float carryWindowS = 0.35f;     // Left/Right harus baru saja aktif sebelum Up

    [Header("Aksi wajah (tanpa kode)")]
    [SerializeField] private List<ActionBinding> bindings = new List<ActionBinding>();

    [Header("Info debug (hanya baca)")]
    [SerializeField] private EyeState debugState;
    [SerializeField] private string debugLabel;
    [SerializeField] private float debugConf;
    [SerializeField] private float debugPacketAgeMs;
    [SerializeField] private string debugActionsHeld;
    [SerializeField] private bool debugLogStateChanges;

    // ---------------- Tipe data ----------------
    [Serializable]
    public class ActionItem
    {
        public string name;   // "mouth_open", "blink", "brow_raise", "smile", "wink_left", "wink_right"
        public bool on;       // sedang aktif
        public int n;         // pencacah pemicu, hanya naik (reset ke 0 jika skrip Python di-restart)
    }

    [Serializable]
    public class ControlPacket
    {
        public int v;
        public long frame_id;
        public bool face;
        public string label;
        public float conf;
        public float yaw;
        public float pitch;
        public ActionItem[] actions;
    }

    [Serializable]
    public class ActionBinding
    {
        public FaceAction action;
        public UnityEvent onPressed;
        public UnityEvent onReleased;
    }

    // ---------------- Internal ----------------
    private const int ActionCount = 6;

    private EyeState _state = EyeState.Neutral;
    private EyeState _candidate = EyeState.Neutral;
    private int _candidateCount;
    private bool _inputEnabled = true;

    private bool _jumpHeld, _attackHeld;
    private float _lastJumpTime = -999f, _lastAttackTime = -999f;
    private float _lastHorizTime = -999f;
    private float _lastHorizDir;
    private float _carryDir;

    private readonly bool[] _actHeld = new bool[ActionCount];
    private readonly bool[] _actSeen = new bool[ActionCount];
    private readonly int[] _actLastN = new int[ActionCount];

    // thread penerima
    private UdpClient _client;
    private Thread _thread;
    private volatile bool _running;
    private readonly object _lock = new object();
    private string _latestJson;
    private long _latestTicks;
    private string _parsedJson;
    private long _lastFrameId = -1;
    private ControlPacket _packet;

    private static readonly Stopwatch Clock = Stopwatch.StartNew();

    // ---------------- Siklus hidup ----------------
    private void Awake()
    {
        Application.runInBackground = true;   // tetap menerima input saat jendela Python yang fokus
    }

    private void OnEnable()
    {
        StartReceiver();
    }

    private void OnDisable()
    {
        ForceNeutral();
        StopReceiver();
    }

    private void StartReceiver()
    {
        if (_running) return;
        try
        {
            _client = new UdpClient(new IPEndPoint(IPAddress.Loopback, port));
            _running = true;
            _thread = new Thread(ReceiveLoop) { IsBackground = true, Name = "ControlUdpReceiver" };
            _thread.Start();
        }
        catch (Exception e)
        {
            UnityEngine.Debug.LogError("PlayerInputHandler: gagal membuka UDP port " + port +
                " (port dipakai skrip Unity lain? matikan penerima UDP lama). " + e.Message);
        }
    }

    private void StopReceiver()
    {
        _running = false;
        try { if (_client != null) _client.Close(); } catch (Exception) { }
        _client = null;
        _thread = null;
    }

    private void ReceiveLoop()
    {
        IPEndPoint any = new IPEndPoint(IPAddress.Any, 0);
        while (_running)
        {
            try
            {
                byte[] data = _client.Receive(ref any);
                string json = Encoding.UTF8.GetString(data);
                lock (_lock) { _latestJson = json; _latestTicks = Clock.ElapsedTicks; }
            }
            catch (SocketException) { if (!_running) break; Thread.Sleep(10); }
            catch (ObjectDisposedException) { break; }
            catch (Exception) { if (!_running) break; Thread.Sleep(10); }
        }
    }

    // ---------------- Per frame ----------------
    private void Update()
    {
        float now = Time.unscaledTime;

        // 1) ambil paket terbaru (parse di thread utama)
        string json; long ticks;
        lock (_lock) { json = _latestJson; ticks = _latestTicks; }

        float ageMs = json == null ? float.MaxValue
            : (float)((Clock.ElapsedTicks - ticks) * 1000.0 / Stopwatch.Frequency);
        debugPacketAgeMs = ageMs > 1e8f ? -1f : ageMs;

        bool fresh = json != null && ageMs <= maxAgeMs;

        if (!_inputEnabled)
        {
            Apply(EyeState.Neutral, now);
            ReleaseAllActions();
            return;
        }

        if (!fresh)
        {
            // tidak ada data baru: langsung aman (Neutral, aksi dilepas), tanpa menunggu debounce
            _candidate = EyeState.Neutral;
            _candidateCount = 0;
            Apply(EyeState.Neutral, now);
            ReleaseAllActions();
            return;
        }

        if (!ReferenceEquals(json, _parsedJson))
        {
            _parsedJson = json;
            try { _packet = JsonUtility.FromJson<ControlPacket>(json); }
            catch (Exception) { _packet = null; }

            // proses hanya paket BARU (frame_id naik); skrip Python yang restart mengulang dari kecil -> terima juga
            if (_packet != null && _packet.frame_id != _lastFrameId)
            {
                _lastFrameId = _packet.frame_id;
                debugLabel = _packet.label;
                debugConf = _packet.conf;
                Step(RawToState(_packet), now);
                ProcessActions(_packet);
            }
        }

        // dipanggil tiap frame agar tombol yang tertunda cooldown tetap ditekan begitu cooldown selesai
        Apply(_state, now);
    }

    private EyeState RawToState(ControlPacket p)
    {
        if (!p.face || p.conf < minConf || string.IsNullOrEmpty(p.label)) return EyeState.Neutral;
        switch (p.label)
        {
            case "left":  return EyeState.Left;
            case "right": return EyeState.Right;
            case "up":    return EyeState.Up;
            case "down":  return EyeState.Down;
            default:      return EyeState.Neutral;   // "center", "none", dan label tak dikenal
        }
    }

    /// <summary>Debounce: state baru harus muncul beberapa paket berturut-turut.</summary>
    private void Step(EyeState observed, float now)
    {
        if (observed == _state)
        {
            _candidate = _state;
            _candidateCount = 0;
            return;
        }

        if (observed == _candidate) _candidateCount++;
        else { _candidate = observed; _candidateCount = 1; }

        int need = observed == EyeState.Neutral ? releaseFrames : enterFrames;
        if (_candidateCount >= need)
        {
            _candidateCount = 0;
            Apply(observed, now);
        }
    }

    /// <summary>Menerapkan state: memperbarui MovementVector dan memicu event.</summary>
    private void Apply(EyeState next, float now)
    {
        EyeState prev = _state;

        if (next != prev)
        {
            if (debugLogStateChanges) UnityEngine.Debug.Log("HeadState: " + prev + " -> " + next);

            // ingat arah jalan terakhir untuk "lompat sambil bergerak"
            if (prev == EyeState.Left || prev == EyeState.Right)
            {
                _lastHorizDir = prev == EyeState.Left ? -1f : 1f;
                _lastHorizTime = now;
            }
            if (next == EyeState.Up)
            {
                _carryDir = 0f;
                if (carryDirectionIntoJump && (now - _lastHorizTime) <= carryWindowS)
                    _carryDir = _lastHorizDir;
            }
            _state = next;
        }
        debugState = _state;

        // --- gerak horizontal ---
        float x = 0f;
        if (_state == EyeState.Left) x = -1f;
        else if (_state == EyeState.Right) x = 1f;
        else if (_state == EyeState.Up && carryDirectionIntoJump) x = _carryDir;
        MovementVector = new Vector2(x, 0f);

        // --- lompat: masuk Up = tekan, keluar Up = lepas (pasangan selalu seimbang) ---
        if (_state == EyeState.Up)
        {
            if (!_jumpHeld && (now - _lastJumpTime) >= jumpCooldownS)
            {
                _jumpHeld = true;
                _lastJumpTime = now;
                if (JumpPressed != null) JumpPressed();
            }
        }
        else if (_jumpHeld)
        {
            _jumpHeld = false;
            if (JumpReleased != null) JumpReleased();
        }

        // --- serang: masuk Down = tekan, keluar Down = lepas ---
        if (_state == EyeState.Down)
        {
            if (!_attackHeld && (now - _lastAttackTime) >= attackCooldownS)
            {
                _attackHeld = true;
                _lastAttackTime = now;
                if (AttackPressed != null) AttackPressed();
            }
        }
        else if (_attackHeld)
        {
            _attackHeld = false;
            if (AttackReleased != null) AttackReleased();
        }
    }

    // ---------------- Aksi wajah ----------------
    private static int ActionIndex(string name)
    {
        switch (name)
        {
            case "mouth_open": return (int)FaceAction.MouthOpen;
            case "blink":      return (int)FaceAction.Blink;
            case "brow_raise": return (int)FaceAction.BrowRaise;
            case "smile":      return (int)FaceAction.Smile;
            case "wink_left":  return (int)FaceAction.WinkLeft;
            case "wink_right": return (int)FaceAction.WinkRight;
            default:           return -1;
        }
    }

    /// <summary>
    /// Pressed dipicu saat pencacah n bertambah (bukan saat 'on' berubah), Released saat 'on' kembali false.
    /// Paket pertama hanya dijadikan acuan (supaya Unity yang dijalankan belakangan tidak memicu aksi lama).
    /// </summary>
    private void ProcessActions(ControlPacket p)
    {
        if (p.actions == null) return;
        for (int i = 0; i < p.actions.Length; i++)
        {
            ActionItem a = p.actions[i];
            if (a == null) continue;
            int k = ActionIndex(a.name);
            if (k < 0) continue;

            if (!_actSeen[k])
            {
                _actSeen[k] = true;
                _actLastN[k] = a.n;
                continue;
            }

            if (a.n < _actLastN[k]) _actLastN[k] = 0;       // Python di-restart: pencacah mulai lagi dari 0
            bool rising = a.n > _actLastN[k];
            _actLastN[k] = a.n;

            if (rising)
            {
                if (_actHeld[k]) FireReleased(k);            // pelepasan di antara dua paket hilang
                _actHeld[k] = true;
                FirePressed(k);
            }
            if (!a.on && _actHeld[k])
            {
                _actHeld[k] = false;
                FireReleased(k);
            }
        }
        UpdateDebugActions();
    }

    private void FirePressed(int k)
    {
        FaceAction fa = (FaceAction)k;
        if (ActionPressed != null) ActionPressed(fa);
        for (int i = 0; i < bindings.Count; i++)
            if (bindings[i] != null && bindings[i].action == fa && bindings[i].onPressed != null)
                bindings[i].onPressed.Invoke();
    }

    private void FireReleased(int k)
    {
        FaceAction fa = (FaceAction)k;
        if (ActionReleased != null) ActionReleased(fa);
        for (int i = 0; i < bindings.Count; i++)
            if (bindings[i] != null && bindings[i].action == fa && bindings[i].onReleased != null)
                bindings[i].onReleased.Invoke();
    }

    private void ReleaseAllActions()
    {
        for (int k = 0; k < ActionCount; k++)
        {
            if (_actHeld[k])
            {
                _actHeld[k] = false;
                FireReleased(k);
            }
        }
        UpdateDebugActions();
    }

    private void UpdateDebugActions()
    {
        string s = "";
        for (int k = 0; k < ActionCount; k++)
            if (_actHeld[k]) s += ((FaceAction)k).ToString() + " ";
        debugActionsHeld = s;
    }

    /// <summary>Paksa Neutral dan lepas semua tombol virtual dan aksi yang sedang "ditekan".</summary>
    public void ForceNeutral()
    {
        _candidate = EyeState.Neutral;
        _candidateCount = 0;
        Apply(EyeState.Neutral, Time.unscaledTime);
        ReleaseAllActions();
    }
}
