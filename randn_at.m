function z = randn_at(pos, n)
% n standard normals from randn after pos draws (doubles, i.e. 2*pos 32-bit words) of the default stream.
% In MATLAB this is rng('default'); rand(pos, 1); randn(n, 1). Octave's own randn is a different algorithm,
% so there the same ziggurat is rebuilt from the Mersenne Twister state file (zig_randn_from_state.m).
  if exist('OCTAVE_VERSION', 'builtin')
    z = zig_randn_from_state(n, 'mt19937_seed5489_state.txt', 2 * pos);
  else
    rng('default'); rand(pos, 1); z = randn(n, 1);
  end
end
