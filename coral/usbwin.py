# windows: the same usb driver on WinUSB, the in-box driver: no libusb, no dll to find. Control and bulk transfers are overlapped
# i/o; AsyncBatch queues every bulk IN before any OUT starts, as the libusb path does (coral/usbdev.py)
import ctypes, time, uuid
from ctypes import wintypes as wt
from tinygrad.helpers import DEBUG

k32, setupapi, winusb, cfgmgr = (ctypes.WinDLL(n, use_last_error=True) for n in ("kernel32", "setupapi", "winusb", "cfgmgr32"))
def bind(dll, name, restype, *argtypes):
  fn = getattr(dll, name)
  fn.restype, fn.argtypes = restype, list(argtypes)
  return fn

class GUID(ctypes.Structure):
  _fields_ = [("Data1", wt.DWORD), ("Data2", wt.WORD), ("Data3", wt.WORD), ("Data4", ctypes.c_ubyte * 8)]
class SP_DEVICE_INTERFACE_DATA(ctypes.Structure):
  _fields_ = [("cbSize", wt.DWORD), ("InterfaceClassGuid", GUID), ("Flags", wt.DWORD), ("Reserved", ctypes.c_size_t)]
class SP_DEVINFO_DATA(ctypes.Structure):
  _fields_ = [("cbSize", wt.DWORD), ("ClassGuid", GUID), ("DevInst", wt.DWORD), ("Reserved", ctypes.c_size_t)]
class WINUSB_SETUP_PACKET(ctypes.Structure):
  _fields_ = [("RequestType", ctypes.c_ubyte), ("Request", ctypes.c_ubyte), ("Value", wt.WORD), ("Index", wt.WORD), ("Length", wt.WORD)]
class OVERLAPPED(ctypes.Structure):
  _fields_ = [("Internal", ctypes.c_size_t), ("InternalHigh", ctypes.c_size_t), ("Offset", wt.DWORD), ("OffsetHigh", wt.DWORD), ("hEvent", wt.HANDLE)]

INVALID = ctypes.c_void_p(-1).value
ERROR_IO_PENDING, WAIT_OBJECT_0, WAIT_TIMEOUT, INFINITE = 997, 0, 258, 0xFFFFFFFF
LIST_PRESENT = 0x100
DIGCF_PRESENT, DIGCF_DEVICEINTERFACE = 0x02, 0x10
SPEED = {0: 1, 1: 2, 2: 3, 3: 4}   # winusb's device speed -> libusb's numbering (1 low .. 4 super), which our callers print
ERRORS = {995: "aborted", 121: "timed out", 31: "device not functioning", 2: "no such device", 6: "invalid handle", 1167: "device disconnected",
          5: "access denied", 32: "in use by another process", 170: "in use by another process", 87: "invalid parameter"}
def message(err:int) -> str: return ERRORS.get(err) or ctypes.FormatError(err).strip()

_CreateFileW = bind(k32, "CreateFileW", wt.HANDLE, wt.LPCWSTR, wt.DWORD, wt.DWORD, wt.HANDLE, wt.DWORD, wt.DWORD, wt.HANDLE)
_CloseHandle = bind(k32, "CloseHandle", wt.BOOL, wt.HANDLE)
_CreateEventW = bind(k32, "CreateEventW", wt.HANDLE, wt.HANDLE, wt.BOOL, wt.BOOL, wt.LPCWSTR)
_ResetEvent = bind(k32, "ResetEvent", wt.BOOL, wt.HANDLE)
_WaitForSingleObject = bind(k32, "WaitForSingleObject", wt.DWORD, wt.HANDLE, wt.DWORD)
_WaitForMultipleObjects = bind(k32, "WaitForMultipleObjects", wt.DWORD, wt.DWORD, ctypes.POINTER(wt.HANDLE), wt.BOOL, wt.DWORD)
_GetOverlappedResult = bind(k32, "GetOverlappedResult", wt.BOOL, wt.HANDLE, ctypes.POINTER(OVERLAPPED), ctypes.POINTER(wt.DWORD), wt.BOOL)
_GetClassDevs = bind(setupapi, "SetupDiGetClassDevsW", wt.HANDLE, ctypes.POINTER(GUID), wt.LPCWSTR, wt.HWND, wt.DWORD)
_EnumInterfaces = bind(setupapi, "SetupDiEnumDeviceInterfaces", wt.BOOL, wt.HANDLE, wt.HANDLE, ctypes.POINTER(GUID), wt.DWORD,
                       ctypes.POINTER(SP_DEVICE_INTERFACE_DATA))
_InterfaceDetail = bind(setupapi, "SetupDiGetDeviceInterfaceDetailW", wt.BOOL, wt.HANDLE, ctypes.POINTER(SP_DEVICE_INTERFACE_DATA), wt.LPWSTR,
                        wt.DWORD, ctypes.POINTER(wt.DWORD), ctypes.POINTER(SP_DEVINFO_DATA))
_InstanceId = bind(setupapi, "SetupDiGetDeviceInstanceIdW", wt.BOOL, wt.HANDLE, ctypes.POINTER(SP_DEVINFO_DATA), wt.LPWSTR, wt.DWORD,
                   ctypes.POINTER(wt.DWORD))
_DestroyList = bind(setupapi, "SetupDiDestroyDeviceInfoList", wt.BOOL, wt.HANDLE)
_Initialize = bind(winusb, "WinUsb_Initialize", wt.BOOL, wt.HANDLE, ctypes.POINTER(wt.HANDLE))
_Free = bind(winusb, "WinUsb_Free", wt.BOOL, wt.HANDLE)
_Control = bind(winusb, "WinUsb_ControlTransfer", wt.BOOL, wt.HANDLE, WINUSB_SETUP_PACKET, ctypes.c_void_p, wt.ULONG, ctypes.POINTER(wt.ULONG),
                ctypes.POINTER(OVERLAPPED))
_Read = bind(winusb, "WinUsb_ReadPipe", wt.BOOL, wt.HANDLE, ctypes.c_ubyte, ctypes.c_void_p, wt.ULONG, ctypes.POINTER(wt.ULONG),
             ctypes.POINTER(OVERLAPPED))
_Write = bind(winusb, "WinUsb_WritePipe", wt.BOOL, wt.HANDLE, ctypes.c_ubyte, ctypes.c_void_p, wt.ULONG, ctypes.POINTER(wt.ULONG),
              ctypes.POINTER(OVERLAPPED))
_Abort = bind(winusb, "WinUsb_AbortPipe", wt.BOOL, wt.HANDLE, ctypes.c_ubyte)
_DeviceInformation = bind(winusb, "WinUsb_QueryDeviceInformation", wt.BOOL, wt.HANDLE, wt.ULONG, ctypes.POINTER(wt.ULONG), ctypes.c_void_p)
_IDListSize = bind(cfgmgr, "CM_Get_Device_ID_List_SizeW", wt.DWORD, ctypes.POINTER(wt.ULONG), wt.LPCWSTR, wt.ULONG)
_IDList = bind(cfgmgr, "CM_Get_Device_ID_ListW", wt.DWORD, wt.LPCWSTR, wt.LPWSTR, wt.ULONG, wt.ULONG)

# a WinUSB device is listed under its own interface class, or under the usb host class when it has none
CLASSES = [GUID.from_buffer_copy(uuid.UUID(g).bytes_le) for g in ("dee824ef-729b-4a0e-9c14-b7117d33a817", "a5dcbf10-6530-11d2-901f-00c04fb951ed")]

def instances(vid:int, pid:int) -> list[str]:
  """instance ids (USB\\VID_..&PID_..\\..) of the present devices with this vid and pid"""
  size = wt.ULONG(0)
  if _IDListSize(ctypes.byref(size), None, LIST_PRESENT) != 0: return []
  buf = ctypes.create_unicode_buffer(size.value)
  if _IDList(None, buf, size.value, LIST_PRESENT) != 0: return []
  prefix = f"USB\\VID_{vid:04X}&PID_{pid:04X}"
  return sorted(s.upper() for s in ctypes.string_at(ctypes.addressof(buf), ctypes.sizeof(buf)).decode("utf-16-le").split("\x00")
                if s.upper().startswith(prefix))

def interface_paths(cls:GUID) -> list[tuple[str, str]]:
  """(instance id, path) of every present interface of a device interface class"""
  hdev = _GetClassDevs(ctypes.byref(cls), None, None, DIGCF_PRESENT | DIGCF_DEVICEINTERFACE)
  if hdev in (None, INVALID): raise ctypes.WinError(ctypes.get_last_error())
  found, index = [], 0
  try:
    while True:
      iface = SP_DEVICE_INTERFACE_DATA()
      iface.cbSize = ctypes.sizeof(iface)
      if not _EnumInterfaces(hdev, None, ctypes.byref(cls), index, ctypes.byref(iface)): break
      info, need = SP_DEVINFO_DATA(), wt.ULONG(0)
      info.cbSize = ctypes.sizeof(info)
      _InterfaceDetail(hdev, ctypes.byref(iface), None, 0, ctypes.byref(need), None)
      buf = ctypes.create_unicode_buffer(need.value // 2 + 1)
      ctypes.cast(buf, ctypes.POINTER(wt.DWORD))[0] = 8        # cbSize of SP_DEVICE_INTERFACE_DETAIL_DATA_W
      if _InterfaceDetail(hdev, ctypes.byref(iface), buf, need.value, None, ctypes.byref(info)):
        instance = ctypes.create_unicode_buffer(1024)
        _InstanceId(hdev, ctypes.byref(info), instance, 1024, None)
        found.append((instance.value.upper(), ctypes.wstring_at(ctypes.addressof(buf) + 4)))
      index += 1
  finally: _DestroyList(hdev)
  return found

def find(vid:int, pid:int) -> bool: return bool(instances(vid, pid))

def wait_for(vid:int, pid:int, timeout:float=10.0) -> float:
  st = time.perf_counter()
  while not find(vid, pid):
    if time.perf_counter() - st > timeout:
      raise TimeoutError(f"usb device {vid:04x}:{pid:04x} did not appear (on Windows the uploaded firmware only starts after a usb port reset, "
                         f"which needs an administrator: pnputil /restart-device on the bootloader's instance)") from None
    time.sleep(0.05)
  if DEBUG >= 1: print(f"{vid:04x}:{pid:04x} appeared after {time.perf_counter()-st:.2f}s")
  return time.perf_counter() - st

class _Xfer:
  """one overlapped request. Its buffer must stay valid until result(), or until the abort that ends it has completed"""
  def __init__(self):
    self.ov = OVERLAPPED()
    self.ov.hEvent = _CreateEventW(None, True, False, None)   # manual reset: stays set until the next start
    self.moved = wt.ULONG(0)
    self.pending, self.error, self.deadline = False, 0, 0.0
  def start(self, issue, timeout:int):
    """issue(overlapped) -> bool starts the request"""
    _ResetEvent(self.ov.hEvent)
    self.moved.value, self.pending, self.error = 0, True, 0
    self.deadline = time.perf_counter() + timeout / 1000
    ctypes.set_last_error(0)
    if not issue(ctypes.byref(self.ov)):
      self.error = ctypes.get_last_error()
      self.pending = self.error == ERROR_IO_PENDING
  def done(self) -> bool: return not self.pending or _WaitForSingleObject(self.ov.hEvent, 0) == WAIT_OBJECT_0
  def result(self, file) -> int:
    """bytes transferred; OSError naming the windows error when the request failed"""
    if self.pending:
      self.pending = False
      ok = _GetOverlappedResult(file, ctypes.byref(self.ov), ctypes.byref(self.moved), False)
      self.error = 0 if ok else ctypes.get_last_error()   # start() left ERROR_IO_PENDING here
    if self.error: raise ctypes.WinError(self.error)
    return self.moved.value

class USBDevice:
  def __init__(self, vid:int, pid:int):
    self.instance = self.file = self.winusb = None
    found, error = instances(vid, pid), None
    for instance in found:
      for cls in CLASSES:
        for owner, path in interface_paths(cls):
          if owner != instance: continue
          try:
            self.file = _CreateFileW(path, 0xC0000000, 3, None, 3, 0x40000000, None)   # read + write, shared, overlapped
            if self.file in (None, INVALID): raise ctypes.WinError(ctypes.get_last_error())
            self.winusb = wt.HANDLE()
            if not _Initialize(self.file, ctypes.byref(self.winusb)): raise ctypes.WinError(ctypes.get_last_error())
            self.instance = instance
            break
          except OSError as e:
            if self.file not in (None, INVALID): _CloseHandle(self.file)
            self.file, self.winusb, error = None, None, e
        if self.winusb is not None: break
      if self.winusb is not None: break
    if self.winusb is None:
      raise RuntimeError(f"usb device {vid:04x}:{pid:04x} not found" if not found else
                         f"usb device {vid:04x}:{pid:04x} cannot be opened: {message(error.winerror)}")
    self.handle = self.file            # the libusb device handle on the other systems
    self.claimed: set[int] = set()
    self.ctl, self.one = _Xfer(), AsyncBatch(self, 1)

  def speed(self) -> int:
    size, speed = wt.ULONG(1), ctypes.c_ubyte(0)
    if _DeviceInformation(self.winusb, 1, ctypes.byref(size), ctypes.byref(speed)) and speed.value in SPEED: return SPEED[speed.value]
    return 0
  def claim(self, iface:int): self.claimed.add(iface)   # a WinUSB interface is opened, not claimed

  def _finish(self, x:_Xfer, what:str, pipe:int) -> int:
    """wait for one request. A timed out one is aborted, and the abort is waited for: no buffer is freed under a live request"""
    if not x.done() and _WaitForSingleObject(x.ov.hEvent, max(0, round((x.deadline - time.perf_counter()) * 1000))) == WAIT_TIMEOUT:
      _Abort(self.winusb, pipe)
      _WaitForSingleObject(x.ov.hEvent, INFINITE)
      x.pending = False
      raise RuntimeError(f"{what}: timed out")
    try: return x.result(self.file)
    except OSError as e: raise RuntimeError(f"{what}: {message(e.winerror)}") from None

  def _control(self, rtype:int, req:int, val:int, idx:int, buf, n:int, timeout:int) -> int:
    """one control transfer on n bytes of buf; returns how many moved"""
    pkt = WINUSB_SETUP_PACKET(rtype, req, val & 0xFFFF, idx & 0xFFFF, n)
    x = self.ctl
    x.start(lambda ov: _Control(self.winusb, pkt, buf, n, ctypes.byref(x.moved), ov), timeout)
    return self._finish(x, f"control transfer {rtype:02x}:{req}", 0)
  def ctrl_out(self, rtype:int, req:int, val:int, idx:int, data:bytes=b'', timeout:int=1000):
    data = bytes(data)
    buf = (ctypes.c_ubyte * max(len(data), 1))()   # a zero length is a request too (dfu's last block): never a one byte buffer
    ctypes.memmove(buf, data, len(data))
    got = self._control(rtype, req, val, idx, buf, len(data), timeout)
    assert got == len(data), f"ctrl_out short {got}/{len(data)}"
  def ctrl_in(self, rtype:int, req:int, val:int, idx:int, n:int, timeout:int=1000) -> bytes:
    buf = (ctypes.c_ubyte * max(n, 1))()
    return bytes(buf[:self._control(rtype, req, val, idx, buf, n, timeout)])

  def bulk_out(self, ep:int, data:bytes|memoryview, timeout:int=6000): self.one.run([(ep, bytes(data))], timeout)
  def bulk_in(self, ep:int, n:int, timeout:int=6000) -> bytes: return self.one.run([(ep, n)], timeout)[0]

  def reset(self):
    # there is no user-mode port reset under WinUSB (libusb's windows backend only resets the pipes): the firmware just uploaded
    # only starts after a real one, an administrator's pnputil /restart-device on this instance, or a replug
    raise RuntimeError(f"the firmware is uploaded but WinUSB cannot reset the usb port to start it: as an administrator run "
                       f"`pnputil /restart-device \"{self.instance}\"`, then start again")
  def close(self):
    if self.winusb is None: return
    for ep in (0x01, 0x81, 0x82): _Abort(self.winusb, ep)
    _Free(self.winusb)
    _CloseHandle(self.file)
    self.file = self.winusb = self.handle = None

# *** async transfers: submit all bulk INs first, then the OUTs, and let WinUSB complete them concurrently ***
class AsyncBatch:
  """reusable set of requests; run([(ep, data_or_len), ...]) -> list of received bytes (None for OUTs)"""
  def __init__(self, dev:USBDevice, n:int=8):
    self.dev, self.xfers, self.bufs = dev, [_Xfer() for _ in range(n)], [None] * n
  def run(self, ops:list[tuple[int, bytes|int]], timeout:int=6000) -> list[bytes|None]:
    assert len(ops) <= len(self.xfers), f"{len(ops)} transfers for {len(self.xfers)} requests"
    n = len(ops)
    ins = [i for i, (ep, _) in enumerate(ops) if ep & 0x80]
    got, out, inflight = [0] * n, [None] * n, []
    def submit(i:int):
      ep, d = ops[i]
      size = d if isinstance(d, int) else len(d)
      if not isinstance(d, int): self.bufs[i] = (ctypes.c_ubyte * size).from_buffer_copy(bytes(d))
      elif self.bufs[i] is None or len(self.bufs[i]) < size: self.bufs[i] = (ctypes.c_ubyte * size)()
      buf, x = self.bufs[i], self.xfers[i]
      ptr, length = (ctypes.byref(buf, got[i]), size - got[i]) if isinstance(d, int) else (buf, size)
      x.start(lambda ov: (_Read if ep & 0x80 else _Write)(self.dev.winusb, ep, ptr, length, ctypes.byref(x.moved), ov), timeout)
      inflight.append(i)
    try:
      for i in ins + [i for i in range(n) if i not in ins]: submit(i)
      while inflight:
        for i in list(inflight):
          x, (ep, d) = self.xfers[i], ops[i]
          if not x.done(): continue
          try: x.result(self.dev.file)
          except OSError as e: raise RuntimeError(f"transfer on ep {ep:#x} failed: {message(e.winerror)}") from None
          inflight.remove(i)
          if not ep & 0x80: continue
          got[i] += x.moved.value
          if got[i] < d: submit(i)               # a short packet ended one device dma: the rest of this output is still coming
          else: out[i] = bytes(self.bufs[i][:got[i]])
        if inflight: self._wait(inflight, ops)
    except RuntimeError:
      # a transfer failed: cancel everything still in flight before anybody touches the device again (a pending bulk OUT the chip
      # cannot drain blocks its usb firmware)
      for i in inflight:
        _Abort(self.dev.winusb, ops[i][0])
        _WaitForSingleObject(self.xfers[i].ov.hEvent, INFINITE)
        self.xfers[i].pending = False
      raise
    return out
  def _wait(self, inflight:list[int], ops:list[tuple[int, bytes|int]]):
    """wait for any of the in-flight requests; the first one past its deadline raises"""
    first = min(inflight, key=lambda i: self.xfers[i].deadline)
    x = self.xfers[first]
    ms = max(0, round((x.deadline - time.perf_counter()) * 1000))
    handles = (wt.HANDLE * len(inflight))(*(self.xfers[i].ov.hEvent for i in inflight))
    n = min(len(handles), 63)            # WaitForMultipleObjects takes 63 handles: beyond that, one slice at a time
    if _WaitForMultipleObjects(n, handles, False, ms if n == len(handles) else min(ms, 1)) == WAIT_TIMEOUT and not x.done() \
       and time.perf_counter() >= x.deadline: raise RuntimeError(f"transfer on ep {ops[first][0]:#x} failed: timed out")
