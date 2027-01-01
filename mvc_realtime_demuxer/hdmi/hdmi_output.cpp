// SyLC native stereo output. The driver owns the HDMI transport and signalling.
#include "stereo_test.h"

namespace {
std::atomic<bool> stop{false}, keep{false};
std::atomic<ULONGLONG> deadline{0};
bool ready = false;
ULONGLONG lastMove = 0;

// The parent can vanish or the driver can stall while entering or leaving
// exclusive mode. This watchdog only ever terminates its own helper process.
void watch(DWORD parent) {
    HANDLE process = OpenProcess(SYNCHRONIZE,FALSE,parent);
    require(process && WaitForSingleObject(process,0) == WAIT_TIMEOUT, "parent missing");
    deadline = GetTickCount64()+15000;
    std::thread([process] {
        HANDLE input = GetStdHandle(STD_INPUT_HANDLE);
        while (!stop) {
            DWORD bytes = 0;
            if (WaitForSingleObject(process,50) != WAIT_TIMEOUT ||
                !PeekNamedPipe(input,nullptr,0,nullptr,&bytes,nullptr) || bytes ||
                (!keep && GetTickCount64() >= deadline)) stop = true;
        }
        CloseHandle(process);
        Sleep(3000);
        TerminateProcess(GetCurrentProcess(), 8);
    }).detach();
}

LRESULT CALLBACK procedure(HWND wnd, UINT message, WPARAM w, LPARAM l) {
    switch (message) {
    case WM_CLOSE: case WM_LBUTTONDBLCLK: stop = true; return 0;
    case WM_ACTIVATEAPP: if (ready && !w) stop = true; break;
    case WM_KEYDOWN:
        if (w == VK_ESCAPE || w == 'F') stop = true;
        if (ready && w == VK_RETURN && !(l & (1LL<<30))) keep = true;
        if (ready && w == VK_SPACE && !(l & (1LL<<30))) puts("SPACE");
        return 0;
    case WM_MOUSEMOVE: case WM_LBUTTONDOWN: case WM_LBUTTONUP: case WM_MOUSEWHEEL: {
        POINT p{GET_X_LPARAM(l), GET_Y_LPARAM(l)};
        if (message == WM_MOUSEWHEEL) ScreenToClient(wnd,&p);
        int delta = message == WM_MOUSEWHEEL ? GET_WHEEL_DELTA_WPARAM(w) : 0;
        if (ready && (message != WM_MOUSEMOVE || GetTickCount64()-lastMove >= 12)) {
            printf("INPUT %u %ld %ld %d %d\n",message,p.x,p.y,(w & MK_LBUTTON) != 0,delta);
            lastMove = GetTickCount64();
            SetCursor(LoadCursorW(nullptr,MAKEINTRESOURCEW(32512)));
        }
        return 0;
    }
    case WM_SETCURSOR: return TRUE;
    case WM_ERASEBKGND: return TRUE;
    }
    return DefWindowProcW(wnd,message,w,l);
}

struct Window {
    HWND h;
    explicit Window(RECT area) {
        WNDCLASSW cls{};
        cls.lpfnWndProc = procedure;
        cls.style = CS_DBLCLKS;
        cls.hInstance = GetModuleHandleW(nullptr);
        cls.lpszClassName = L"SyLCNativeHDMI";
        require(RegisterClassW(&cls)!=0, "window class");
        h = CreateWindowExW(0,cls.lpszClassName,L"SyLC HDMI 3D",WS_POPUP,
            area.left,area.top,width,height,nullptr,nullptr,cls.hInstance,nullptr);
        require(h != nullptr, "output window");
    }
    ~Window() { DestroyWindow(h); }
};

template<class Sink>
void playback(Pair& pair, Sink& sink, Nvidia* nv, HWND hwnd, const Display& display) {
    bool kept = false, draw = true;
    ULONGLONG lastCheck = 0, start = GetTickCount64(), count = 0;
    while (!stop) {
        MSG m{};
        while (PeekMessageW(&m,nullptr,0,0,PM_REMOVE)) {
            TranslateMessage(&m);
            DispatchMessageW(&m);
        }
        if (stop) break;
        ULONGLONG now = GetTickCount64();
        if (now-lastMove > 2000) SetCursor(nullptr);
        if (!kept && keep) { kept = draw = true; puts("KEPT"); }
        if (ready && now-lastCheck > 500) {
            lastCheck = now;
            require(GetForegroundWindow()==hwnd && !IsIconic(hwnd) &&
                    MonitorFromWindow(hwnd,MONITOR_DEFAULTTONULL)==display.desc.Monitor, "lost output focus");
            require(!nv || nv->active(), "NVIDIA stereo deactivated");
        }
        if (pair.take()) draw = true;
        if (!draw) { Sleep(1); continue; }
        sink.present(!kept);
        ++count;
        if (!ready) {
            if (nv && !nv->active()) {
                require(now-start < 2000,"NVIDIA stereo did not activate");
                continue;
            }
            DEVMODEW mode{};
            mode.dmSize = sizeof(mode);
            require(EnumDisplaySettingsW(display.desc.DeviceName,ENUM_CURRENT_SETTINGS,&mode)!=0,"display readback");
            printf("DESKTOP %lux%lu @ %lu\n",mode.dmPelsWidth,mode.dmPelsHeight,mode.dmDisplayFrequency);
            require(mode.dmPelsWidth==width && mode.dmPelsHeight==height &&
                    (mode.dmDisplayFrequency==23 || mode.dmDisplayFrequency==24), "unexpected display mode");
            deadline = GetTickCount64()+25000;
            ready = true;
            puts("TRIAL");
        }
        draw = false;
    }
    printf("END pairs=%llu kept=%d\n",count,kept);
}

int run(int argc, wchar_t** argv) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    std::wstring op = argc>1 ? argv[1] : L"";
    bool probe = op == L"--probe", test = op == L"--selftest", inspect = op == L"--check-pair";
    bool play = op == L"--play" && argc == 7;
    require((argc==2 && (probe || test)) || (inspect && argc==4) || play, "use --probe or --selftest");
    if (play) watch(wcstoul(argv[6],nullptr,10));
    double fps = play && !wcscmp(argv[5],L"24") ? 24. : 24000./1001.;
    ComPtr<IDXGIFactory2> factory;
    check(CreateDXGIFactory1(IID_PPV_ARGS(&factory)), "DXGI factory");
    Nvidia driver;
    Display d = scan(factory.Get(),driver,play || inspect ? argv[2] : nullptr,fps);
    if (probe) {
        auto select = driver.get<int>(0x5e8f0bec);
        if (select) driver.report("Stereo_SetDriverMode (process only)",select(2));
        // Check the actual D3D9Ex device as well as the exported entry points.
        // No Activate, no Present, no exclusive window, no change of resolution.
        Window hidden({});
        ComPtr<IDirect3D9Ex> api;
        check(Direct3DCreate9Ex(D3D_SDK_VERSION,&api), "D3D9 probe");
        for (UINT a=0; a<api->GetAdapterCount(); ++a) {
            D3DADAPTER_IDENTIFIER9 id{};
            if (FAILED(api->GetAdapterIdentifier(a,0,&id)) || id.VendorId != 0x10de) continue;
            D3DPRESENT_PARAMETERS pp{};
            pp.Windowed = TRUE;
            pp.hDeviceWindow = hidden.h;
            pp.BackBufferWidth = pp.BackBufferHeight = 32;
            pp.SwapEffect = D3DSWAPEFFECT_DISCARD;
            ComPtr<IDirect3DDevice9Ex> dev;
            HRESULT hr = api->CreateDeviceEx(a,D3DDEVTYPE_HAL,hidden.h,D3DCREATE_HARDWARE_VERTEXPROCESSING,
                                             &pp,nullptr,&dev);
            auto mode = Stereo9::timing(api.Get(),a,fps);
            printf("D3D9Ex %s windowed=0x%08lX 1080p cinemaHz=%u\n",id.DeviceName,hr,mode.RefreshRate);
            auto create = driver.get<IUnknown*,void**>(0xac7e37f4);
            if (SUCCEEDED(hr) && create) {
                driver.report("Stereo_CreateHandleFromIUnknown (D3D9Ex)",create(dev.Get(),&driver.handle));
                driver.detach();
            }
        }
        return 0;
    }
    if (test) {
        check(factory->EnumAdapters1(0,&d.adapter), "test adapter");
        ComPtr<IDXGIOutput> out;
        check(d.adapter->EnumOutputs(0,&out), "test display");
        check(out->GetDesc(&d.desc), "test monitor");
    }
    require(d.adapter && d.desc.Monitor,"display disappeared");
    std::wstring path = play ? argv[4] : L"test";
    if (path == L"auto") path = d.stereo.Width ? L"dxgi" : L"nv9";
    bool nine = path == L"nv9";
    Nvidia* nv = nine || path==L"nv11" ? &driver : nullptr;
    if (play) {
        printf("BACKEND %ls target=%ls fps=%.3f\n",path.c_str(),d.desc.DeviceName,fps);
        require(nv || path==L"dxgi","unknown output");
        if (nv) {
            require(d.vendor==0x10de,"display is not driven by NVIDIA");
            nv->direct(); // before creating any Direct3D device
        } else require(d.stereo.Width != 0,"no enabled stereo timing");
        if (path==L"nv11") require(d.mono.Width != 0,"no enabled 1080p24 timing");
    }
    Window window(d.desc.DesktopCoordinates);
    Pair pair(d.adapter.Get());
    if (test) { synthetic(pair,window.h,d.desc.Monitor,d.adapter.Get()); return 0; }
    pair.open(reinterpret_cast<HANDLE>(_wcstoui64(argv[3],nullptr,10)));
    require(pair.take(1500),"no source picture");
    if (inspect) { test_pair(pair,window.h,d.desc.Monitor,false); return 0; }
    require(!stop,"cancelled before fullscreen");
    ShowWindow(window.h,SW_SHOW);
    SetForegroundWindow(window.h);
    require(GetForegroundWindow()==window.h,"output could not take focus");
    if (nine) {
        Stereo9 sink(pair,nv);
        sink.start(window.h,d.desc.Monitor,fps,false);
        playback(pair,sink,nv,window.h,d);
    } else {
        Stereo11 sink(pair,nv);
        sink.start(factory.Get(),d,window.h);
        playback(pair,sink,nv,window.h,d);
    }
    return 0;
}
} // namespace

int wmain(int argc, wchar_t** argv) {
    setvbuf(stdout,nullptr,_IONBF,0);
    int rc = 0;
    try { rc = run(argc,argv); }
    catch (const std::exception& e) { printf("STOP %s\n",e.what()); rc = 2; }
    stop = true;
    return rc;
}
