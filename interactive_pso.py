import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px

class InteractivePSO:
    def __init__(self, num_particles=25, num_iterations=100, bounds=(-10, 10)):
        """
        Interactive PSO simulator
        
        Args:
            num_particles (int): Number of particles in swarm
            num_iterations (int): Number of iterations to run
            bounds (tuple): Search space bounds (min, max)
        """
        self.num_particles = num_particles
        self.num_iterations = num_iterations
        self.bounds = bounds
        self.dimension = 3  # 3D optimization
        
    def objective_function(self, x, y, z):
        """Objective function: f(x,y,z) = x^2 + y^2 + z^2"""
        return x**2 + y**2 + z**2
    
    def run_pso(self, w, c1, c2, seed=42, verbose=True):
        """
        Run PSO with user-specified parameters
        
        Args:
            w (float): Inertia weight
            c1 (float): Cognitive coefficient  
            c2 (float): Social coefficient
            seed (int): Random seed for reproducibility
            verbose (bool): Print progress information
            
        Returns:
            dict: Complete PSO results including trajectories and metrics
        """
        if verbose:
            print(f"🚀 Running PSO with parameters:")
            print(f"   ω (Inertia): {w}")
            print(f"   c₁ (Cognitive): {c1}")  
            print(f"   c₂ (Social): {c2}")
            print(f"   Particles: {self.num_particles}")
            print(f"   Iterations: {self.num_iterations}")
            print(f"   Search bounds: {self.bounds}")
            print("-" * 50)
        
        np.random.seed(seed)
        
        # Initialize particles
        positions = np.random.uniform(self.bounds[0], self.bounds[1], 
                                    (self.num_particles, self.dimension))
        velocities = np.random.uniform(-abs(self.bounds[1]-self.bounds[0])*0.1, 
                                     abs(self.bounds[1]-self.bounds[0])*0.1,
                                     (self.num_particles, self.dimension))
        
        # Personal bests
        personal_best_positions = positions.copy()
        personal_best_fitness = np.array([self.objective_function(p[0], p[1], p[2]) 
                                        for p in positions])
        
        # Global best
        global_best_idx = np.argmin(personal_best_fitness)
        global_best_position = personal_best_positions[global_best_idx].copy()
        global_best_fitness = personal_best_fitness[global_best_idx]
        
        # Storage for results
        position_history = [positions.copy()]
        global_best_history = [global_best_fitness]
        global_best_positions = [global_best_position.copy()]
        velocity_magnitudes = []
        diversity_history = []
        fitness_history = []
        
        # PSO iterations
        for iteration in range(self.num_iterations):
            # Calculate current metrics
            centroid = np.mean(positions, axis=0)
            distances = np.sqrt(np.sum((positions - centroid)**2, axis=1))
            diversity = np.mean(distances)
            diversity_history.append(diversity)
            
            vel_mags = np.sqrt(np.sum(velocities**2, axis=1))
            velocity_magnitudes.append(np.mean(vel_mags))
            
            current_fitness = np.array([self.objective_function(p[0], p[1], p[2]) for p in positions])
            fitness_history.append(current_fitness.copy())
            
            # Update velocities (PSO formula)
            r1 = np.random.random((self.num_particles, self.dimension))
            r2 = np.random.random((self.num_particles, self.dimension))
            
            velocities = (w * velocities + 
                         c1 * r1 * (personal_best_positions - positions) +
                         c2 * r2 * (global_best_position - positions))
            
            # Update positions
            positions = positions + velocities
            
            # Apply boundary constraints
            positions = np.clip(positions, self.bounds[0], self.bounds[1])
            
            # Evaluate fitness
            fitness = np.array([self.objective_function(p[0], p[1], p[2]) for p in positions])
            
            # Update personal bests
            improvement_mask = fitness < personal_best_fitness
            personal_best_positions[improvement_mask] = positions[improvement_mask]
            personal_best_fitness[improvement_mask] = fitness[improvement_mask]
            
            # Update global best
            best_idx = np.argmin(personal_best_fitness)
            if personal_best_fitness[best_idx] < global_best_fitness:
                global_best_position = personal_best_positions[best_idx].copy()
                global_best_fitness = personal_best_fitness[best_idx]
            
            # Store results
            position_history.append(positions.copy())
            global_best_history.append(global_best_fitness)
            global_best_positions.append(global_best_position.copy())
            
            # Progress updates
            if verbose and (iteration + 1) % 20 == 0:
                print(f"Iteration {iteration + 1:3d}: Best Fitness = {global_best_fitness:.6f}, "
                      f"Diversity = {diversity:.4f}, Avg Velocity = {np.mean(vel_mags):.4f}")
        
        if verbose:
            print("-" * 50)
            print(f"🎯 Final Results:")
            print(f"   Best Fitness: {global_best_fitness:.8f}")
            print(f"   Best Position: ({global_best_position[0]:.6f}, {global_best_position[1]:.6f}, {global_best_position[2]:.6f})")
            print(f"   Final Diversity: {diversity_history[-1]:.6f}")
        
        return {
            'positions': np.array(position_history),
            'global_best_fitness': np.array(global_best_history),
            'global_best_positions': np.array(global_best_positions),
            'diversity': np.array(diversity_history),
            'velocity_magnitudes': np.array(velocity_magnitudes),
            'fitness_history': fitness_history,
            'final_fitness': global_best_fitness,
            'final_position': global_best_position,
            'parameters': {'w': w, 'c1': c1, 'c2': c2}
        }
    
    def create_comprehensive_visualization(self, result):
        """Create comprehensive visualization of PSO run"""
        
        # Create subplot layout
        fig = make_subplots(
            rows=3, cols=3,
            subplot_titles=[
                '🎯 Convergence Curve', '🌍 3D Particle Animation', '📊 Swarm Diversity',
                '⚡ Velocity Magnitude', '📈 Fitness Distribution', '🎪 Particle Trajectories',
                '🔄 Parameter Impact', '📍 Final Positions vs Target', '📋 Performance Metrics'
            ],
            specs=[
                [{"secondary_y": False}, {"type": "scatter3d"}, {"secondary_y": False}],
                [{"secondary_y": False}, {"secondary_y": False}, {"type": "scatter3d"}],
                [{"type": "bar"}, {"type": "scatter3d"}, {"type": "table"}]
            ]
        )
        
        params = result['parameters']
        iterations = range(len(result['global_best_fitness']))
        
        # 1. Convergence curve
        fig.add_trace(
            go.Scatter(
                x=list(iterations),
                y=result['global_best_fitness'],
                mode='lines+markers',
                name='Best Fitness',
                line=dict(color='red', width=3),
                marker=dict(size=4)
            ),
            row=1, col=1
        )
        
        # 2. 3D Animation setup (initial frame)
        initial_positions = result['positions'][0]
        initial_fitness = [self.objective_function(p[0], p[1], p[2]) for p in initial_positions]
        
        fig.add_trace(
            go.Scatter3d(
                x=initial_positions[:, 0],
                y=initial_positions[:, 1],
                z=initial_positions[:, 2],
                mode='markers',
                marker=dict(
                    size=6,
                    color=initial_fitness,
                    colorscale='Viridis',
                    opacity=0.8,
                    showscale=True,
                    colorbar=dict(title="Fitness", x=0.65, len=0.3)
                ),
                name='Particles',
                showlegend=False
            ),
            row=1, col=2
        )
        
        # Add target point
        fig.add_trace(
            go.Scatter3d(
                x=[0], y=[0], z=[0],
                mode='markers',
                marker=dict(size=12, color='gold', symbol='diamond'),
                name='Target',
                showlegend=False
            ),
            row=1, col=2
        )
        
        # 3. Swarm diversity
        fig.add_trace(
            go.Scatter(
                x=list(range(len(result['diversity']))),
                y=result['diversity'],
                mode='lines',
                name='Diversity',
                line=dict(color='blue', width=2),
                showlegend=False
            ),
            row=1, col=3
        )
        
        # 4. Velocity magnitude
        fig.add_trace(
            go.Scatter(
                x=list(range(len(result['velocity_magnitudes']))),
                y=result['velocity_magnitudes'],
                mode='lines',
                name='Velocity',
                line=dict(color='green', width=2),
                showlegend=False
            ),
            row=2, col=1
        )
        
        # 5. Final fitness distribution
        final_fitness = [self.objective_function(p[0], p[1], p[2]) for p in result['positions'][-1]]
        fig.add_trace(
            go.Histogram(
                x=final_fitness,
                nbinsx=15,
                name='Final Fitness Dist',
                marker_color='purple',
                opacity=0.7,
                showlegend=False
            ),
            row=2, col=2
        )
        
        # 6. Particle trajectories (sample of particles)
        sample_particles = [0, 1, 2, 3, 4]  # Show first 5 particles
        colors = ['red', 'blue', 'green', 'orange', 'purple']
        
        for i, particle_idx in enumerate(sample_particles):
            trajectory = result['positions'][:, particle_idx, :]
            fig.add_trace(
                go.Scatter3d(
                    x=trajectory[:, 0],
                    y=trajectory[:, 1],
                    z=trajectory[:, 2],
                    mode='lines',
                    line=dict(color=colors[i], width=3),
                    name=f'P{particle_idx}',
                    showlegend=False
                ),
                row=2, col=3
            )
        
        # 7. Parameter impact bars
        param_names = ['ω (Inertia)', 'c₁ (Cognitive)', 'c₂ (Social)']
        param_values = [params['w'], params['c1'], params['c2']]
        
        fig.add_trace(
            go.Bar(
                x=param_names,
                y=param_values,
                marker_color=['red', 'blue', 'green'],
                name='Parameters',
                showlegend=False
            ),
            row=3, col=1
        )
        
        # 8. Final positions comparison
        final_positions = result['positions'][-1]
        final_fitness = [self.objective_function(p[0], p[1], p[2]) for p in final_positions]
        
        fig.add_trace(
            go.Scatter3d(
                x=final_positions[:, 0],
                y=final_positions[:, 1],
                z=final_positions[:, 2],
                mode='markers',
                marker=dict(
                    size=8,
                    color=final_fitness,
                    colorscale='RdYlBu_r',
                    opacity=0.8
                ),
                name='Final Positions',
                showlegend=False
            ),
            row=3, col=2
        )
        
        # Add target for final positions
        fig.add_trace(
            go.Scatter3d(
                x=[0], y=[0], z=[0],
                mode='markers',
                marker=dict(size=15, color='gold', symbol='diamond'),
                name='Target',
                showlegend=False
            ),
            row=3, col=2
        )
        
        # 9. Performance metrics table
        convergence_iter = self.find_convergence_iteration(result['global_best_fitness'])
        
        fig.add_trace(
            go.Table(
                header=dict(values=['Metric', 'Value']),
                cells=dict(values=[
                    ['Final Fitness', 'Best Position X', 'Best Position Y', 'Best Position Z', 
                     'Convergence Iter', 'Final Diversity', 'Avg Final Velocity'],
                    [f"{result['final_fitness']:.6f}",
                     f"{result['final_position'][0]:.4f}",
                     f"{result['final_position'][1]:.4f}", 
                     f"{result['final_position'][2]:.4f}",
                     f"{convergence_iter}",
                     f"{result['diversity'][-1]:.4f}",
                     f"{result['velocity_magnitudes'][-1]:.4f}"]
                ])
            ),
            row=3, col=3
        )
        
        # Update layout
        fig.update_layout(
            title=dict(
                text=f"PSO Analysis Dashboard - ω={params['w']}, c₁={params['c1']}, c₂={params['c2']}",
                x=0.5,
                font=dict(size=16)
            ),
            height=1000,
            showlegend=True
        )
        
        # Update axis labels
        fig.update_xaxes(title_text="Iteration", row=1, col=1)
        fig.update_yaxes(title_text="Best Fitness", type="log", row=1, col=1)
        fig.update_xaxes(title_text="Iteration", row=1, col=3)
        fig.update_yaxes(title_text="Diversity", row=1, col=3)
        fig.update_xaxes(title_text="Iteration", row=2, col=1)
        fig.update_yaxes(title_text="Velocity Magnitude", row=2, col=1)
        fig.update_xaxes(title_text="Fitness Value", row=2, col=2)
        fig.update_yaxes(title_text="Count", row=2, col=2)
        
        return fig
    
    def create_simple_visualization(self, result):
        """Create a simpler, more robust visualization"""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=['Convergence Curve', 'Final 3D Positions', 'Diversity Over Time', 'Performance Summary'],
            specs=[[{"secondary_y": False}, {"type": "scatter3d"}],
                   [{"secondary_y": False}, {"type": "bar"}]]
        )
        
        # 1. Convergence
        fig.add_trace(
            go.Scatter(x=list(range(len(result['global_best_fitness']))), 
                      y=result['global_best_fitness'],
                      mode='lines+markers', name='Best Fitness'),
            row=1, col=1
        )
        
        # 2. Final positions
        final_positions = result['positions'][-1]
        final_fitness = [self.objective_function(p[0], p[1], p[2]) for p in final_positions]
        
        fig.add_trace(
            go.Scatter3d(x=final_positions[:, 0], y=final_positions[:, 1], z=final_positions[:, 2],
                        mode='markers', marker=dict(size=6, color=final_fitness, colorscale='Viridis'),
                        name='Particles'),
            row=1, col=2
        )
        
        fig.add_trace(
            go.Scatter3d(x=[0], y=[0], z=[0], mode='markers', 
                        marker=dict(size=12, color='red', symbol='diamond'), name='Target'),
            row=1, col=2
        )
        
        # 3. Diversity
        fig.add_trace(
            go.Scatter(x=list(range(len(result['diversity']))), y=result['diversity'],
                      mode='lines', name='Diversity'),
            row=2, col=1
        )
        
        # 4. Summary bars
        params = result['parameters']
        fig.add_trace(
            go.Bar(x=['ω', 'c₁', 'c₂'], y=[params['w'], params['c1'], params['c2']],
                  name='Parameters'),
            row=2, col=2
        )
        
        fig.update_layout(title=f"PSO Results - ω={params['w']}, c₁={params['c1']}, c₂={params['c2']}", height=600)
        return fig
    
    def create_static_final_plot(self, result):
        """Create static plot of final positions"""
        final_positions = result['positions'][-1]
        final_fitness = [self.objective_function(p[0], p[1], p[2]) for p in final_positions]
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter3d(
            x=final_positions[:, 0], y=final_positions[:, 1], z=final_positions[:, 2],
            mode='markers',
            marker=dict(size=8, color=final_fitness, colorscale='Viridis', colorbar=dict(title="Fitness")),
            name='Final Particles'
        ))
        
        fig.add_trace(go.Scatter3d(
            x=[0], y=[0], z=[0], mode='markers',
            marker=dict(size=15, color='red', symbol='diamond'),
            name='Target (0,0,0)'
        ))
        
        params = result['parameters']
        fig.update_layout(
            title=f"Final Particle Positions - ω={params['w']}, c₁={params['c1']}, c₂={params['c2']}",
            scene=dict(xaxis_title="X", yaxis_title="Y", zaxis_title="Z")
        )
        
        return fig
    
    def find_convergence_iteration(self, fitness_history, threshold=1e-6):
        """Find when algorithm converged"""
        for i in range(1, len(fitness_history)):
            if abs(fitness_history[i] - fitness_history[i-1]) < threshold:
                return i
        return len(fitness_history) - 1
    
    def create_animation(self, result, speed=200):
        """Create animated visualization of particle movement"""
        positions = result['positions']
        global_best_positions = result['global_best_positions']
        
        frames = []
        
        for iteration in range(len(positions)):
            current_positions = positions[iteration]
            fitness_values = [self.objective_function(p[0], p[1], p[2]) for p in current_positions]
            
            frame_data = [
                # Particles
                go.Scatter3d(
                    x=current_positions[:, 0],
                    y=current_positions[:, 1], 
                    z=current_positions[:, 2],
                    mode='markers',
                    marker=dict(
                        size=8,
                        color=fitness_values,
                        colorscale='Viridis',
                        opacity=0.8,
                        colorbar=dict(title="Fitness")
                    ),
                    name='Particles',
                    text=[f"Particle {i}<br>Fitness: {f:.4f}" for i, f in enumerate(fitness_values)]
                ),
                # Global best
                go.Scatter3d(
                    x=[global_best_positions[iteration][0]],
                    y=[global_best_positions[iteration][1]],
                    z=[global_best_positions[iteration][2]],
                    mode='markers',
                    marker=dict(size=12, color='red', symbol='diamond'),
                    name='Global Best'
                ),
                # Target
                go.Scatter3d(
                    x=[0], y=[0], z=[0],
                    mode='markers',
                    marker=dict(size=15, color='gold', symbol='diamond'),
                    name='Target'
                )
            ]
            
            frames.append(go.Frame(data=frame_data, name=str(iteration)))
        
        fig = go.Figure(data=frames[0].data, frames=frames)
        
        fig.update_layout(
            updatemenus=[{
                "buttons": [
                    {"args": [None, {"frame": {"duration": speed, "redraw": True},
                                    "fromcurrent": True}], "label": "▶ Play", "method": "animate"},
                    {"args": [[None], {"frame": {"duration": 0, "redraw": True},
                                      "mode": "immediate"}], "label": "⏸ Pause", "method": "animate"}
                ],
                "direction": "left", "pad": {"r": 10, "t": 87}, "showactive": False,
                "type": "buttons", "x": 0.1, "xanchor": "right", "y": 0, "yanchor": "top"
            }],
            sliders=[{
                "active": 0, "yanchor": "top", "xanchor": "left", "currentvalue": {
                    "font": {"size": 20}, "prefix": "Iteration:", "visible": True, "xanchor": "right"
                },
                "transition": {"duration": 300, "easing": "cubic-in-out"},
                "pad": {"b": 10, "t": 50}, "len": 0.9, "x": 0.1, "y": 0,
                "steps": [{"args": [[k], {"frame": {"duration": 300, "redraw": True},
                                          "mode": "immediate"}], "label": str(k), "method": "animate"}
                         for k in range(len(positions))]
            }],
            title=f"PSO Animation - ω={result['parameters']['w']}, c₁={result['parameters']['c1']}, c₂={result['parameters']['c2']}",
            scene=dict(
                xaxis_title="X", yaxis_title="Y", zaxis_title="Z",
                camera=dict(eye=dict(x=1.5, y=1.5, z=1.5))
            ),
            height=700
        )
        
        return fig

def main():
    """Main interactive interface"""
    print("🎮 Interactive PSO Parameter Explorer")
    print("=" * 50)
    print("Explore how ω (inertia), c₁ (cognitive), and c₂ (social) parameters")
    print("affect Particle Swarm Optimization behavior!")
    print("=" * 50)
    
    # Initialize PSO
    pso = InteractivePSO(num_particles=25, num_iterations=80, bounds=(-10, 10))
    
    while True:
        print("\n📝 Enter PSO Parameters:")
        
        try:
            # Get user input with better error handling
            try:
                w_input = input("ω (Inertia weight, typical: 0.1-1.0): ").strip()
                w = float(w_input.replace(',', '.'))  # Handle locale-specific decimal separator
            except ValueError:
                print("❌ Invalid input for ω (inertia weight). Please enter a valid number.")
                continue
                
            try:
                c1_input = input("c₁ (Cognitive coefficient, typical: 0.5-4.0): ").strip()
                c1 = float(c1_input.replace(',', '.'))  # Handle locale-specific decimal separator
            except ValueError:
                print("❌ Invalid input for c₁ (cognitive coefficient). Please enter a valid number.")
                continue
                
            try:
                c2_input = input("c₂ (Social coefficient, typical: 0.5-4.0): ").strip()
                c2 = float(c2_input.replace(',', '.'))  # Handle locale-specific decimal separator
            except ValueError:
                print("❌ Invalid input for c₂ (social coefficient). Please enter a valid number.")
                continue
            
            print(f"\n🔧 You entered: ω={w}, c₁={c1}, c₂={c2}")
            
            # Validate parameters
            if w < 0 or w > 2:
                print("⚠️ Warning: ω outside typical range (0-1)")
            if c1 < 0 or c1 > 5:
                print("⚠️ Warning: c₁ outside typical range (0.5-4)")
            if c2 < 0 or c2 > 5:
                print("⚠️ Warning: c₂ outside typical range (0.5-4)")
            
            print("\n🚀 Running PSO simulation...")
            
            # Run PSO
            result = pso.run_pso(w, c1, c2, verbose=True)
            
            # Create visualizations with separate error handling
            try:
                print("\n📊 Creating comprehensive visualization...")
                dashboard = pso.create_comprehensive_visualization(result)
                dashboard.show()
            except Exception as e:
                print(f"⚠️ Error creating dashboard visualization: {e}")
            
            try:
                print("\n🎬 Creating animation...")
                animation = pso.create_animation(result)
                animation.show()
            except Exception as e:
                print(f"⚠️ Error creating animation: {e}")
            
            # Ask for continuation
            print("\n" + "="*50)
            continue_choice = input("🔄 Try different parameters? (y/n): ").lower().strip()
            
            if continue_choice != 'y':
                break
                
        except Exception as e:
            print(f"❌ Unexpected error: {e}")
            print("Please try again with valid inputs.")
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
    
    print("\n🎯 Thanks for exploring PSO parameters!")
    print("Key takeaways:")
    print("• High ω = more exploration, slower convergence")
    print("• High c₁ = more self-reliance, less social influence") 
    print("• High c₂ = faster convergence, risk of premature convergence")

if __name__ == "__main__":
    main()