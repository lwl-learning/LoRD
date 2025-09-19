clc, clear, close all;

clc, clear, close all;

% --- Global settings
addpath("ClusteringMeasure\");
addpath("Ncut9-master\");
RS = RandStream("mlfg6331_64", Seed=6666);  % set random stream for reproducibility
opts = struct("t_max", 1e3, "delta_v", 1e-4);
numInitTest = 50;

% --- Load dataset
[X, gnd, m, n, k] = loadData("ORL");
S = get_S(X);

% --- Initialization
V0 = cell(4, 1);
V0{1} = ncutW(gather(double(S)), k) + 0.2;  % construct the first initial V by using NCut
V0{2} = DCD(S, V0{1}, 1.2, opts);
V0{3} = DCD(S, V0{1}, 2, opts);
V0{4} = DCD(S, V0{1}, 5, opts);

%% train with alpha = 1
[V, losses, deltaVars] = deal(cell(4, 1));
[ACC, NMI, PUR, F1] = deal(zeros(4, 1));
for i = 1:4
    [V{i}, losses{i}, deltaVars{i}] = DCD(S, V0{i}, 1, opts);
    [~, Y] = max(V{i}, [], 2);

    ACC(i) = sum(gnd == bestMap(gnd, Y)') / n;
    [~, NMI(i)] = compute_nmi(gnd, Y);
    PUR(i) = purity(k, Y, gnd);
    F1(i) = my_compute_f(gnd', Y);
end

% select one with the smallest loss as the final result
approx_error = cellfun(@(loss) loss(end, 1), losses);
[~, idx] = min(approx_error);

disp("DCD:");
disp("ACC = " + num2str(ACC(idx)));
disp("NMI = " + num2str(NMI(idx)));
disp("PUR = " + num2str(PUR(idx)));
disp("F1 = " + num2str(F1(idx)));
