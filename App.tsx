


import React, { useRef, useEffect, useState } from 'react';
import { initWebGPU, runFrame, resize } from './webgpu/engine';
import { SolverParams, RenderOptions, WorkspaceMode, GameState } from './types';

// Constants for Default State
const DEFAULT_PARAMS: SolverParams = {
  targetX: 0.5,
  targetY: 0.2,
  targetZ: 0.5,
  stepHeight: 0.4,
  duration: 1.0,
  strideFreq: 0.8,
  playbackTime: 0.0,
  gaitStyle: 0, // 0: Walk

  // New Defaults
  strideWidth: 0.12,
  armSwing: 1.0,
  hipBounce: 1.0,
  liftHeight: 0.12,
};

const DEFAULT_CAMERA = {
  theta: 0.5,
  phi: 0.5,
  radius: 4.5,
};

const App: React.FC = () => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);

  // Simulation Params
  const [params, setParams] = useState<SolverParams>({...DEFAULT_PARAMS});
  
  // Render Options & App State
  const [renderOpts, setRenderOpts] = useState<RenderOptions>({
    showGrid: true,
    showTrail: true,
    showCharacter: true,
    workspaceMode: 'biped', // Default to biped for gait demo
    isPlaying: true,
  });

  // Game Mode State
  const [gameState, setGameState] = useState<GameState>({
      position: [0, 0, 0],
      velocity: [0, 0, 0],
      yaw: 0,
      pitch: 0.3
  });
  const [isGameActive, setIsGameActive] = useState(false);
  const [gamepadIndex, setGamepadIndex] = useState<number | null>(null);

  // Camera State
  const [camera, setCamera] = useState({...DEFAULT_CAMERA});

  // Refs for loop access
  const paramsRef = useRef(params);
  const cameraRef = useRef(camera);
  const renderOptsRef = useRef(renderOpts);
  const gameStateRef = useRef(gameState);
  
  // Input State Refs
  const keys = useRef<{ [key: string]: boolean }>({});
  const smoothedInput = useRef(0.0); // For Lerping input
  
  const isDraggingCamera = useRef(false);
  const lastMouse = useRef({ x: 0, y: 0 });

  useEffect(() => { paramsRef.current = params; }, [params]);
  useEffect(() => { cameraRef.current = camera; }, [camera]);
  useEffect(() => { renderOptsRef.current = renderOpts; }, [renderOpts]);
  useEffect(() => { gameStateRef.current = gameState; }, [gameState]);

  // --- GAMEPAD POLLING ---
  useEffect(() => {
      const onConnect = (e: GamepadEvent) => {
          console.log("Gamepad connected:", e.gamepad.id);
          setGamepadIndex(e.gamepad.index);
      };
      const onDisconnect = () => setGamepadIndex(null);
      window.addEventListener("gamepadconnected", onConnect);
      window.addEventListener("gamepaddisconnected", onDisconnect);
      return () => {
          window.removeEventListener("gamepadconnected", onConnect);
          window.removeEventListener("gamepaddisconnected", onDisconnect);
      }
  }, []);

  // Game Loop Logic (Velocity & Position)
  const updateGamePhysics = (dt: number) => {
      const state = gameStateRef.current;
      const k = keys.current;
      const p = paramsRef.current;
      
      let forward = 0;
      let strafe = 0;
      let isSprinting = k['shift'];
      let crouchVal = 0.0;
      
      // Keyboard Input
      if (k['w']) forward += 1;
      if (k['s']) forward -= 1;
      if (k['a']) strafe -= 1;
      if (k['d']) strafe += 1;
      
      // Gamepad Input
      const gamepads = navigator.getGamepads();
      if (gamepads[0]) {
          const gp = gamepads[0];
          const deadzone = 0.15;
          
          // Left Stick (Move)
          if (Math.abs(gp.axes[0]) > deadzone) strafe += gp.axes[0];
          if (Math.abs(gp.axes[1]) > deadzone) forward -= gp.axes[1]; // Y inverted
          
          // Right Stick (Look)
          if (Math.abs(gp.axes[2]) > deadzone) {
              state.yaw -= gp.axes[2] * 2.0 * dt;
          }
          if (Math.abs(gp.axes[3]) > deadzone) {
              state.pitch += gp.axes[3] * 2.0 * dt;
              state.pitch = Math.max(0.1, Math.min(1.5, state.pitch));
          }

          // Sprint: Button 10 (L3) or Button 7 (RT) or Button 1 (East)
          // RT is usually Button 7. Check value for analog control
          if (gp.buttons[10]?.pressed || (gp.buttons[7] && gp.buttons[7].value > 0.5) || gp.buttons[1]?.pressed) {
              isSprinting = true;
          }
          
          // Crouch / Stance Widen: Left Trigger (Button 6)
          if (gp.buttons[6]) {
              crouchVal = gp.buttons[6].value;
          }
      }

      // Physics Tuning: Speed must match animation stride * freq
      // Walk ~ 1.4 m/s. Run ~ 4.5 m/s.
      let speedBase = 1.4;
      if (isSprinting) speedBase = 4.5;
      
      // Apply Dynamic Gait Params from Controller
      // Crouch widens stance and lowers lift
      // Default Width 0.12. Max 0.3.
      p.strideWidth = 0.12 + (crouchVal * 0.15); 
      p.liftHeight = 0.12 - (crouchVal * 0.05);
      
      // Calculate Input Magnitude for Solver
      const rawInputMag = Math.min(1.0, Math.sqrt(forward*forward + strafe*strafe));
      
      // SMOOTHING
      const lerpSpeed = 5.0; 
      smoothedInput.current = smoothedInput.current + (rawInputMag - smoothedInput.current) * lerpSpeed * dt;
      
      const sVal = smoothedInput.current;
      
      // Update Gait Params based on Smoothed Input
      if (renderOptsRef.current.workspaceMode === 'game') {
          // Pass smoothed intensity as TargetX
          p.targetX = sVal; 

          if (sVal < 0.1) {
              p.gaitStyle = 0; 
          } else if (isSprinting && sVal > 0.5) {
              p.gaitStyle = 1; 
          } else {
              p.gaitStyle = 0; 
          }
      }

      // Physics Integration
      if (rawInputMag > 0.1) {
          const yaw = state.yaw;
          const dirX = forward; 
          const dirZ = strafe; 
          const normLen = Math.sqrt(dirX*dirX + dirZ*dirZ);
          
          if (normLen > 0) {
              const ndx = dirX / normLen;
              const ndz = dirZ / normLen;
              
              const worldDx = Math.sin(yaw) * ndx + Math.cos(yaw) * ndz;
              const worldDz = Math.cos(yaw) * ndx - Math.sin(yaw) * ndz;
              
              state.position[0] += worldDx * speedBase * rawInputMag * dt;
              state.position[2] += worldDz * speedBase * rawInputMag * dt;
          }
      }
  };

  // Keyboard Controls
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      keys.current[e.key.toLowerCase()] = true;
      if (document.activeElement?.tagName === 'INPUT') return;

      const p = paramsRef.current;
      const speed = 0.05;
      
      if (renderOptsRef.current.workspaceMode !== 'game') {
        switch(e.key.toLowerCase()) {
            case 'w': setParams({...p, targetZ: p.targetZ + speed}); break;
            case 's': setParams({...p, targetZ: p.targetZ - speed}); break;
            case 'a': setParams({...p, targetX: p.targetX - speed}); break;
            case 'd': setParams({...p, targetX: p.targetX + speed}); break;
            case ' ': setRenderOpts(o => ({...o, isPlaying: !o.isPlaying})); break;
        }
      }
    };
    const handleKeyUp = (e: KeyboardEvent) => {
        keys.current[e.key.toLowerCase()] = false;
    };
    window.addEventListener('keydown', handleKeyDown);
    window.addEventListener('keyup', handleKeyUp);
    return () => {
        window.removeEventListener('keydown', handleKeyDown);
        window.removeEventListener('keyup', handleKeyUp);
    };
  }, []);

  // WebGPU Engine Loop
  useEffect(() => {
    if(!canvasRef.current) return;
    
    let engine: any = null;
    let animationId: number;
    let running = true;
    let lastTime = performance.now();

    const init = async () => {
      try {
        engine = await initWebGPU(canvasRef.current!);
        
        const updateSize = () => {
           if (!containerRef.current) return;
           const width = window.innerWidth * window.devicePixelRatio;
           const height = window.innerHeight * window.devicePixelRatio;
           resize(engine, width, height);
        };
        updateSize();
        
        window.addEventListener('resize', updateSize);

        const render = () => {
          if (!running) return;
          const now = performance.now();
          const dt = Math.min((now - lastTime) / 1000, 0.1);
          lastTime = now;
          
          const p = paramsRef.current;
          const cam = cameraRef.current;
          const opts = renderOptsRef.current;
          const game = gameStateRef.current;
          
          if (opts.isPlaying) {
             let speedMod = 1.0;
             if (opts.workspaceMode === 'game') {
                 // Match playback speed to physical velocity intensity
                 // Idle: 0.5x, Walk: 1.0x, Run: 1.5x
                 const intensity = p.targetX; 
                 speedMod = 0.5 + intensity * 1.0; 
             }
             p.playbackTime = (p.playbackTime + dt * p.strideFreq * speedMod) % 1.0;
          }

          const gamepads = navigator.getGamepads();
          const hasGamepadInput = gamepads[0] && (
              Math.abs(gamepads[0].axes[0]) > 0.1 || 
              Math.abs(gamepads[0].axes[1]) > 0.1 ||
              gamepads[0].buttons[6].pressed
          );

          if (opts.workspaceMode === 'game') {
              if (isGameActive || hasGamepadInput) {
                  updateGamePhysics(dt);
              } else {
                  // Decay input when idle
                  const lerpSpeed = 5.0;
                  smoothedInput.current = smoothedInput.current + (0.0 - smoothedInput.current) * lerpSpeed * dt;
                  p.targetX = smoothedInput.current;
                  if (p.targetX < 0.1) p.gaitStyle = 0;
              }
          }
          
          runFrame(engine, p, cam, opts, game);
          animationId = requestAnimationFrame(render);
        };
        render();

        return () => {
          window.removeEventListener('resize', updateSize);
        };
      } catch (err) {
        console.error("WebGPU Init Failed:", err);
      }
    };

    const cleanup = init();

    return () => {
      running = false;
      cancelAnimationFrame(animationId);
    };
  }, [isGameActive]); 

  const handleMouseDown = (e: React.MouseEvent) => {
    if (renderOpts.workspaceMode === 'game') {
        if (!isGameActive) {
            canvasRef.current?.requestPointerLock();
        }
        return;
    }
    if ((e.target as HTMLElement).closest('.ui-layer')) return;
    isDraggingCamera.current = true;
    lastMouse.current = { x: e.clientX, y: e.clientY };
  };

  const handleMouseUp = () => {
    isDraggingCamera.current = false;
  };

  const handleMouseMove = (e: React.MouseEvent) => {
    if (renderOpts.workspaceMode === 'game' && isGameActive) {
        const sensitivity = 0.002;
        const state = gameStateRef.current;
        state.yaw -= e.movementX * sensitivity;
        state.pitch = Math.max(0.1, Math.min(1.5, state.pitch + e.movementY * sensitivity));
        return;
    }
    if (!isDraggingCamera.current) return;
    const dx = e.clientX - lastMouse.current.x;
    const dy = e.clientY - lastMouse.current.y;
    lastMouse.current = { x: e.clientX, y: e.clientY };
    const sensitivity = 0.008;
    setCamera(prev => {
      const newTheta = prev.theta - dx * sensitivity;
      const newPhi = Math.max(0.1, Math.min(Math.PI / 2 - 0.1, prev.phi + dy * sensitivity));
      return { ...prev, theta: newTheta, phi: newPhi };
    });
  };

  const handleWheel = (e: React.WheelEvent) => {
    const zoomSpeed = 0.005;
    setCamera(prev => ({
      ...prev,
      radius: Math.max(1.0, Math.min(20.0, prev.radius + e.deltaY * zoomSpeed))
    }));
  };
  
  useEffect(() => {
      const change = () => setIsGameActive(document.pointerLockElement === canvasRef.current);
      document.addEventListener('pointerlockchange', change);
      return () => document.removeEventListener('pointerlockchange', change);
  }, []);

  const resetScene = () => {
    setParams({...DEFAULT_PARAMS});
    setCamera({...DEFAULT_CAMERA});
    setGameState({ position: [0,0,0], velocity: [0,0,0], yaw: 0, pitch: 0.3 });
  };

  return (
    <div 
      className="relative w-full h-screen bg-[#050505] text-white overflow-hidden selection:bg-cyan-500/30"
      onMouseDown={handleMouseDown}
      onMouseUp={handleMouseUp}
      onMouseLeave={handleMouseUp}
      onMouseMove={handleMouseMove}
      onWheel={handleWheel}
    >
        <div ref={containerRef} className="absolute inset-0 z-0">
            <canvas ref={canvasRef} className="w-full h-full block" />
        </div>

        {renderOpts.workspaceMode === 'game' && !isGameActive && gamepadIndex === null && (
            <div className="absolute inset-0 z-50 flex items-center justify-center bg-black/40 backdrop-blur-sm">
                <div className="bg-black/80 p-8 rounded-2xl border border-cyan-500/30 text-center space-y-4 shadow-[0_0_50px_rgba(6,182,212,0.2)]">
                    <h2 className="text-2xl font-bold text-cyan-400">GAME MODE</h2>
                    <p className="text-gray-400 max-w-xs">Click capture mouse OR use Controller.</p>
                    <div className="text-sm text-gray-500 font-mono space-y-1">
                        <p>WASD / Left Stick to Move</p>
                        <p>SHIFT / R2 to Run</p>
                        <p>L2 to Crouch/Sneak</p>
                    </div>
                </div>
            </div>
        )}
        
        {renderOpts.workspaceMode === 'game' && (isGameActive || gamepadIndex !== null) && (
            <div className="absolute inset-0 pointer-events-none flex items-center justify-center">
                 <div className="w-1 h-1 bg-cyan-400 rounded-full shadow-[0_0_4px_cyan]"></div>
            </div>
        )}

        <div className={`absolute inset-0 z-10 pointer-events-none flex flex-col justify-between p-4 transition-opacity duration-300 ${isGameActive ? 'opacity-0' : 'opacity-100'}`}>
            <header className="ui-layer pointer-events-auto flex items-center justify-between mb-4">
                <div className="flex items-center space-x-4">
                    <div className="flex items-center space-x-3 bg-black/60 backdrop-blur-xl border border-white/10 rounded-full px-4 py-2 shadow-lg">
                        <div className={`w-2 h-2 rounded-full shadow-[0_0_8px] animate-pulse ${gamepadIndex !== null ? 'bg-green-400 shadow-green-500' : 'bg-cyan-400 shadow-cyan-500'}`}></div>
                        <span className="font-semibold text-gray-100 tracking-wide text-xs uppercase">
                            {gamepadIndex !== null ? 'Controller Active' : '4D IK Solver'}
                        </span>
                    </div>

                    <GlassPanel className="flex p-1 space-x-1 rounded-full">
                        <WorkspaceTab 
                           active={renderOpts.workspaceMode === 'leg'} 
                           onClick={() => setRenderOpts(o => ({...o, workspaceMode: 'leg'}))}
                           label="Leg Prototype"
                        />
                        <WorkspaceTab 
                           active={renderOpts.workspaceMode === 'biped'} 
                           onClick={() => setRenderOpts(o => ({...o, workspaceMode: 'biped'}))}
                           label="Biped Assembly"
                        />
                        <WorkspaceTab 
                           active={renderOpts.workspaceMode === 'game'} 
                           onClick={() => setRenderOpts(o => ({...o, workspaceMode: 'game'}))}
                           label="Game Mode"
                        />
                    </GlassPanel>
                </div>

                <div className="flex items-center space-x-2">
                    <button onClick={() => setCamera(DEFAULT_CAMERA)} className="bg-black/60 backdrop-blur-xl border border-white/10 px-3 py-1.5 rounded-full hover:bg-white/10 transition-colors text-[10px] font-medium text-gray-300">Reset Cam</button>
                    <button onClick={resetScene} className="bg-black/60 backdrop-blur-xl border border-white/10 px-3 py-1.5 rounded-full hover:bg-white/10 transition-colors text-[10px] font-medium text-gray-300">Reset All</button>
                </div>
            </header>

            <div className="flex-1 flex items-start justify-between relative">
                <div className="ui-layer pointer-events-auto flex flex-col space-y-3">
                    <GlassPanel className="p-1.5 flex flex-col space-y-2 items-center w-10">
                        <ToggleIcon active={renderOpts.showGrid} onClick={() => setRenderOpts(p => ({...p, showGrid: !p.showGrid}))} icon="Grid" tooltip="Grid"/>
                        <ToggleIcon active={renderOpts.showTrail} onClick={() => setRenderOpts(p => ({...p, showTrail: !p.showTrail}))} icon="Trail" tooltip="Ghost Trail"/>
                        <ToggleIcon active={renderOpts.showCharacter} onClick={() => setRenderOpts(p => ({...p, showCharacter: !p.showCharacter}))} icon="Bone" tooltip="Skeleton"/>
                    </GlassPanel>
                </div>

                <GlassPanel className="ui-layer pointer-events-auto w-72 max-h-[calc(100vh-160px)] overflow-y-auto custom-scrollbar flex flex-col gap-1 p-0">
                    <div className="px-4 py-3 border-b border-white/10 bg-white/5">
                        <h2 className="text-xs font-semibold text-gray-200 uppercase tracking-wider">Parameters</h2>
                    </div>
                    
                    <div className="p-4 space-y-6">
                        {renderOpts.workspaceMode === 'biped' && (
                            <Section title="Locomotion Style">
                                <div className="grid grid-cols-3 gap-1 p-1 bg-black/40 rounded-lg">
                                    {['Walk', 'Run', 'Sneak'].map((style, idx) => (
                                        <button
                                            key={style}
                                            onClick={() => setParams(p => ({...p, gaitStyle: idx}))}
                                            className={`text-[10px] py-1.5 rounded-md font-medium transition-all ${
                                                params.gaitStyle === idx 
                                                ? 'bg-cyan-500/20 text-cyan-300 shadow-sm' 
                                                : 'text-gray-500 hover:text-gray-300'
                                            }`}
                                        >
                                            {style}
                                        </button>
                                    ))}
                                </div>
                            </Section>
                        )}
                        {renderOpts.workspaceMode === 'biped' && <div className="h-px bg-white/5 w-full"></div>}

                        <Section title="Gait Dynamics">
                            <ScrubInput label="Stride Width" value={params.strideWidth} onChange={(v: number) => setParams(p => ({...p, strideWidth: v}))} min={0.05} max={0.4}/>
                            <ScrubInput label="Step Lift" value={params.liftHeight} onChange={(v: number) => setParams(p => ({...p, liftHeight: v}))} min={0.05} max={0.4}/>
                            <ScrubInput label="Arm Swing" value={params.armSwing} onChange={(v: number) => setParams(p => ({...p, armSwing: v}))} min={0} max={2.0}/>
                            <ScrubInput label="Hip Bounce" value={params.hipBounce} onChange={(v: number) => setParams(p => ({...p, hipBounce: v}))} min={0} max={2.0}/>
                        </Section>

                        <div className="h-px bg-white/5 w-full"></div>
                        
                        <Section title="Core Params">
                            <ScrubInput label="Target X (Speed)" value={params.targetX} onChange={(v: number) => setParams(p => ({...p, targetX: v}))} min={0} max={1}/>
                            <ScrubInput label="Stride Freq" value={params.strideFreq} onChange={(v: number) => setParams(p => ({...p, strideFreq: v}))} min={0.1} max={3.0}/>
                        </Section>
                    </div>
                </GlassPanel>
            </div>

            <div className="ui-layer pointer-events-auto w-full mt-4">
                <GlassPanel className="w-full h-14 flex items-center px-4 space-x-4">
                   <button 
                     onClick={() => setRenderOpts(o => ({...o, isPlaying: !o.isPlaying}))}
                     className="w-8 h-8 flex items-center justify-center rounded-full bg-white/10 hover:bg-white/20 transition-colors text-white"
                   >
                     {renderOpts.isPlaying ? (
                       <svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="4" width="4" height="16"/><rect x="14" y="4" width="4" height="16"/></svg>
                     ) : (
                       <svg width="12" height="12" viewBox="0 0 24 24" fill="currentColor"><path d="M8 5v14l11-7z"/></svg>
                     )}
                   </button>
                   
                   <div className="flex flex-col w-full">
                       <div className="flex justify-between text-[10px] text-gray-400 mb-1 font-mono uppercase">
                           <span>Start</span>
                           <span>Timeline Playback ({(params.playbackTime * 100).toFixed(0)}%)</span>
                           <span>End</span>
                       </div>
                       <TimelineScrubber value={params.playbackTime} onChange={(v: number) => setParams(p => ({...p, playbackTime: v}))}/>
                   </div>
                </GlassPanel>
            </div>
        </div>
    </div>
  );
};

// UI Components
const GlassPanel = ({ children, className }: { children?: React.ReactNode, className?: string }) => (
    <div className={`bg-[#0a0a0a]/80 backdrop-blur-xl border border-white/10 rounded-xl shadow-2xl ${className}`}>
        {children}
    </div>
);

const Section = ({ title, children }: { title: string, children?: React.ReactNode }) => (
    <div className="space-y-3">
        <h3 className="text-[10px] font-bold text-cyan-500/80 uppercase tracking-widest pl-1">{title}</h3>
        <div className="space-y-2">
            {children}
        </div>
    </div>
);

const WorkspaceTab = ({ active, onClick, label }: any) => (
    <button 
        onClick={onClick}
        className={`px-4 py-1.5 rounded-full text-[10px] font-medium transition-all duration-200 ${
            active 
            ? 'bg-cyan-500/20 text-cyan-400 border border-cyan-500/30' 
            : 'text-gray-400 hover:text-gray-200 hover:bg-white/5 border border-transparent'
        }`}
    >
        {label}
    </button>
);

const ToggleIcon = ({ active, onClick, icon, tooltip }: any) => {
    const icons: any = {
        Grid: <path d="M3 3h18v18H3V3zm6 0v18M15 3v18M3 9h18M3 15h18" stroke="currentColor" strokeWidth="1.5" fill="none"/>,
        Trail: <path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7z M12 9a3 3 0 1 1 0 6 3 3 0 0 1 0-6z" stroke="currentColor" strokeWidth="1.5" fill="none"/>,
        Bone: <path d="M12 2v20 M12 4l-4 4 M12 4l4 4" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />,
    };

    return (
        <button 
            onClick={onClick}
            title={tooltip}
            className={`w-8 h-8 rounded-lg flex items-center justify-center transition-all duration-200 ${active ? 'bg-cyan-500/20 text-cyan-400 border border-cyan-500/30' : 'text-gray-500 hover:bg-white/5 hover:text-gray-300'}`}
        >
            <svg width="14" height="14" viewBox="0 0 24 24">
                {icons[icon]}
            </svg>
        </button>
    )
};

const ScrubInput = ({ label, value, onChange, min = -5, max = 5 }: any) => {
    const ref = useRef<HTMLDivElement>(null);
    const [isDragging, setIsDragging] = useState(false);

    const handleMouseDown = (e: React.MouseEvent) => {
        setIsDragging(true);
        e.preventDefault();
        
        const startX = e.clientX;
        const startVal = value;

        const handleMove = (moveEvent: MouseEvent) => {
            const delta = moveEvent.clientX - startX;
            const range = max - min;
            const change = delta * (range / 200); 
            const newVal = Math.min(max, Math.max(min, startVal + change));
            onChange(newVal);
        };

        const handleUp = () => {
            setIsDragging(false);
            document.removeEventListener('mousemove', handleMove);
            document.removeEventListener('mouseup', handleUp);
        };

        document.addEventListener('mousemove', handleMove);
        document.addEventListener('mouseup', handleUp);
    };

    const percent = Math.min(100, Math.max(0, ((value - min) / (max - min)) * 100));

    return (
        <div className="group">
            <div className="flex justify-between text-[10px] mb-1 text-gray-400">
                <span>{label}</span>
                <span className={`${isDragging ? 'text-cyan-400' : 'text-gray-500'}`}>{value.toFixed(2)}</span>
            </div>
            <div 
                ref={ref}
                onMouseDown={handleMouseDown}
                className={`relative h-6 bg-black/40 rounded border border-white/5 overflow-hidden cursor-ew-resize hover:border-white/20 transition-colors ${isDragging ? 'border-cyan-500/50' : ''}`}
            >
                <div 
                    className={`absolute top-0 left-0 bottom-0 bg-gradient-to-r from-cyan-900/30 to-cyan-500/30 transition-all duration-75`}
                    style={{ width: `${percent}%` }}
                ></div>
                <div 
                    className="absolute top-0 bottom-0 w-0.5 bg-cyan-400/50 shadow-[0_0_10px_rgba(34,211,238,0.5)]"
                    style={{ left: `${percent}%` }}
                ></div>
            </div>
        </div>
    );
};

const TimelineScrubber = ({ value, onChange }: any) => {
    const ref = useRef<HTMLDivElement>(null);
    
    const handleMouseDown = (e: React.MouseEvent) => {
        const update = (cX: number) => {
            if (!ref.current) return;
            const rect = ref.current.getBoundingClientRect();
            const pct = Math.max(0, Math.min(1, (cX - rect.left) / rect.width));
            onChange(pct);
        };
        
        update(e.clientX);
        
        const handleMove = (ev: MouseEvent) => {
             ev.preventDefault();
             update(ev.clientX);
        };
        const handleUp = () => {
             document.removeEventListener('mousemove', handleMove);
             document.removeEventListener('mouseup', handleUp);
        };
        document.addEventListener('mousemove', handleMove);
        document.addEventListener('mouseup', handleUp);
    };

    return (
        <div 
            ref={ref}
            onMouseDown={handleMouseDown}
            className="relative h-6 w-full bg-black/50 rounded overflow-hidden cursor-pointer border border-white/10 group hover:border-white/20"
        >
             <div className="absolute inset-0 flex flex-col justify-center space-y-1 opacity-20">
                 <div className="h-px bg-white w-full"></div>
                 <div className="h-px bg-white w-full"></div>
             </div>

             <div 
                 className="absolute top-0 bottom-0 w-0.5 bg-orange-500 shadow-[0_0_8px_rgba(249,115,22,1)] z-10"
                 style={{ left: `${value * 100}%` }}
             >
                 <div className="absolute -top-1 -left-1.5 w-3 h-2 bg-orange-500 rounded-sm"></div>
             </div>
             
             <div 
                 className="absolute top-0 bottom-0 left-0 bg-white/5"
                 style={{ width: `${value * 100}%` }}
             ></div>
        </div>
    )
}

export default App;
