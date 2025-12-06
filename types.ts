
export type WorkspaceMode = 'leg' | 'biped' | 'game';

export interface SolverParams {
  targetX: number;
  targetY: number;
  targetZ: number;
  stepHeight: number;
  duration: number;
  strideFreq: number;
  playbackTime: number; // 0.0 to 1.0
  gaitStyle: number; // 0=Walk, 1=Run, 2=Sneak
  
  // New Gait Dynamics
  strideWidth: number;
  armSwing: number;
  hipBounce: number;
  liftHeight: number;
}

export interface RenderOptions {
  showGrid: boolean;
  showTrail: boolean;
  showCharacter: boolean;
  workspaceMode: WorkspaceMode;
  isPlaying: boolean;
}

export interface GameState {
    position: [number, number, number];
    velocity: [number, number, number]; // Internal velocity
    yaw: number;
    pitch: number;
}
